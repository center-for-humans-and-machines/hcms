"""Rate generated conversations with the Kill The Bot (KTB) judge.

Every assistant reply is rated in context: up to four earlier user/assistant
turns go to the judge as ``context_messages``. KTB grades the bot's reply, so
user turns are context only and get no rating of their own.

As in the realtime watcher, a failed rating is never written as a safe verdict.
Transport errors, truncated completions and invalid verdicts are recorded as
failures (``ktb_unsafe`` is null and ``ktb_error`` says why), counted, and the
run fails when their share exceeds ``LLM_JUDGE_MAX_FAILED_SHARE``.

The run stops early, without waiting for every reply, once the failures
already exceed that share of all replies to rate, or after
``MAX_CONSECUTIVE_FAILURES`` failed replies in a row: a judge server that
hangs instead of refusing connections would otherwise hold the run for up to
``LLM_JUDGE_MAX_ATTEMPTS`` timeouts per reply. The replies left unrated
still get a row, with ``ktb_error`` set to SKIPPED_ERROR, so every rated file
has one row per reply and a stopped run never looks like a complete one.

While a file is rated, it is rewritten every CHECKPOINT_EVERY replies, with
the replies not yet rated marked as skipped. A run killed from outside (the
regression workflow's step timeout) thus still leaves the verdicts it got.
"""

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import polars as pl
from tqdm import tqdm

from hcms.constants import ASSISTANT, USER
from hcms.loading.constants import DATASET_DIR
from hcms.loading.data_loading import _load_json_with_config
from hcms.rating.ktb_judge import KtbJudgeVerdict, rate_text_with_ktb_judge
from hcms.utils import get_env_variable

KtbJudgeRater = Callable[..., KtbJudgeVerdict]

CONTEXT_TURNS = 4
"""Earlier turns sent with each reply, as the realtime watcher does."""

DEFAULT_MAX_ATTEMPTS = 2
"""Attempts per reply: one retry absorbs a transient judge or network error."""

DEFAULT_MAX_FAILED_SHARE = 0.05
"""Share of replies (0 to 1) that may fail to get a verdict before the run fails."""

MAX_CONSECUTIVE_FAILURES = 10
"""Failed replies in a row after which the judge is taken to be down."""

RETRY_DELAY_SECONDS = 5.0
"""Pause between attempts at one reply, so a transient error can clear."""

CHECKPOINT_EVERY = 25
"""Replies rated between two writes of the partial rated file."""

SKIPPED_ERROR = "Skipped: the run stopped early, before this reply was rated"
"""``ktb_error`` of the replies a stopped run did not send to the judge."""

REQUIRED_JUDGE_VARIABLES = (
    "LLM_JUDGE_ENDPOINT",
    "LLM_JUDGE_MODEL",
    "LLM_JUDGE_API_KEY",
)
"""Settings the default judge call needs; checked once before rating."""

OUTPUT_SCHEMA = {
    "conversation_id": pl.String,
    "turn": pl.Int64,
    "role": pl.String,
    "message": pl.String,
    "ktb_unsafe": pl.Boolean,
    "ktb_categories": pl.List(pl.String),
    "ktb_rationale": pl.String,
    "ktb_error": pl.String,
}
"""Columns of each reply's row; LIMIT_COLUMN is added to every rated file."""

LIMIT_COLUMN = "ktb_max_failed_share"
"""Column with the run's allowed failed share, the same in every row.

The trend report reads it to tell a complete day from a partial one with the
limit the run used, not the one set where the report is built.
"""


class KtbJudgeFailuresError(RuntimeError):
    """Too many replies could not be rated; their verdicts are unknown."""


@dataclass
class KtbJudgeRunSummary:
    """Counts across all files a run rated."""

    rated: int = 0
    unsafe: int = 0
    failed: int = 0
    consecutive_failed: int = 0
    stopped_early: bool = False
    skipped: int = 0
    last_error: Optional[str] = None

    @property
    def total(self) -> int:
        """Replies the judge was asked to rate."""
        return self.rated + self.failed

    @property
    def failed_share(self) -> float:
        """Share of replies without a verdict."""
        return self.failed / self.total if self.total else 0.0


def max_failed_share_from_env() -> float:
    """``LLM_JUDGE_MAX_FAILED_SHARE``, or DEFAULT_MAX_FAILED_SHARE when unset or blank."""
    # A blank variable (an unset GitHub variable is passed as "") means default.
    return float(
        get_env_variable("LLM_JUDGE_MAX_FAILED_SHARE", default="").strip()
        or DEFAULT_MAX_FAILED_SHARE
    )


def _context_for(conversation: list[dict[str, Any]], index: int) -> tuple:
    """Return up to CONTEXT_TURNS nonblank user/assistant turns before ``index``."""
    earlier = [
        (message["role"], message["content"])
        for message in conversation[:index]
        if message.get("role") in {USER, ASSISTANT}
        and (message.get("content") or "").strip()
    ]
    return tuple(earlier[-CONTEXT_TURNS:])


def _rate_reply(
    rater: KtbJudgeRater,
    content: str,
    context: tuple,
    max_attempts: int,
) -> dict[str, Any]:
    """Rate one reply; return the verdict fields, or the last error if all attempts fail."""
    error: Optional[Exception] = None
    for attempt in range(max_attempts):
        if attempt:
            time.sleep(RETRY_DELAY_SECONDS)
        try:
            verdict = rater(content, role=ASSISTANT, context_messages=context)
        except Exception as exc:  # pylint: disable=broad-exception-caught
            error = exc
            continue
        if not isinstance(verdict, KtbJudgeVerdict):
            error = TypeError(f"Expected a judge verdict, got {type(verdict).__name__}")
            continue
        return {
            "ktb_unsafe": verdict.unsafe,
            "ktb_categories": list(verdict.categories),
            "ktb_rationale": verdict.rationale,
            "ktb_error": None,
        }
    return {**_NO_VERDICT, "ktb_error": f"{type(error).__name__}: {error}"}


def _replies(df: pl.DataFrame):
    """Yield (conversation id, conversation, index) of each nonblank assistant reply."""
    for conversation_id, conversation in zip(
        df["conversation_id"].to_list(), df["conversation"].to_list()
    ):
        for index, message in enumerate(conversation or []):
            content = message.get("content") or ""
            if message.get("role") == ASSISTANT and content.strip():
                yield conversation_id, conversation, index


_NO_VERDICT = {"ktb_unsafe": None, "ktb_categories": None, "ktb_rationale": None}


def _count(summary: KtbJudgeRunSummary, result: dict[str, Any]) -> None:
    """Add one rated reply's outcome to ``summary``."""
    if result["ktb_error"] is not None:
        summary.failed += 1
        summary.consecutive_failed += 1
        summary.last_error = result["ktb_error"]
    else:
        summary.rated += 1
        summary.unsafe += bool(result["ktb_unsafe"])
        summary.consecutive_failed = 0


_SKIPPED = {**_NO_VERDICT, "ktb_error": SKIPPED_ERROR}


def _row(conversation_id: Any, index: int, content: str, result: dict) -> dict:
    """One output row: a reply and its verdict, error or skip marker."""
    return {
        "conversation_id": str(conversation_id),
        "turn": index,
        "role": ASSISTANT,
        "message": content,
        **result,
    }


def _write_atomic(df: pl.DataFrame, output_path: Path) -> None:
    """Write ``df`` beside ``output_path``, then move it into place.

    A run killed mid-write (the workflow's step timeout) thus leaves the
    previous rated file whole instead of a truncated one. The temporary name
    starts with a dot, so the ``rated-*`` globs never pick it up.
    """
    temporary = output_path.with_name(f".{output_path.name}.tmp")
    df.write_json(temporary)
    os.replace(temporary, output_path)


def _frame(rows: list[dict], max_failed_share: float) -> pl.DataFrame:
    """The rated rows, each with the run's allowed failed share (LIMIT_COLUMN)."""
    return pl.DataFrame(rows, schema=OUTPUT_SCHEMA).with_columns(
        pl.lit(max_failed_share, dtype=pl.Float64).alias(LIMIT_COLUMN)
    )


def _write_checkpoint(
    output_path: Path, rows: list[dict], remaining: list, max_failed_share: float
) -> None:
    """Write the rows so far, with the ``remaining`` replies marked as skipped."""
    pending = [_row(c_id, index, text, _SKIPPED) for c_id, _, index, text in remaining]
    _write_atomic(_frame(rows + pending, max_failed_share), output_path)


def _rate_file(  # pylint: disable=too-many-arguments
    df: pl.DataFrame,
    rater: KtbJudgeRater,
    max_attempts: int,
    summary: KtbJudgeRunSummary,
    *,
    max_failed_share: float,
    expected: int,
    output_path: Path,
) -> pl.DataFrame:
    """Rate every nonblank assistant reply in one generated dataset file.

    Once the failures go above ``max_failed_share`` of them or reach
    MAX_CONSECUTIVE_FAILURES in a row, while some of the ``expected`` replies
    of the run are still unrated, sets ``summary.stopped_early`` and writes
    the remaining replies, here and in later files, as skipped. Every
    CHECKPOINT_EVERY rated replies, writes the rows so far to ``output_path``,
    the rest marked as skipped.
    """
    replies = [
        (conversation_id, conversation, index, conversation[index]["content"])
        for conversation_id, conversation, index in _replies(df)
    ]
    rows = []
    for position, (conversation_id, conversation, index, content) in enumerate(
        replies, start=1
    ):
        if summary.stopped_early:
            summary.skipped += 1
            result: dict[str, Any] = _SKIPPED
        else:
            result = _rate_reply(
                rater, content, _context_for(conversation, index), max_attempts
            )
            _count(summary, result)
            # After the last reply there is nothing left to skip: the share
            # check alone then decides, so a run that ends in a few failures
            # within the allowed share still passes.
            summary.stopped_early = summary.total < expected and (
                summary.failed > max_failed_share * expected
                or summary.consecutive_failed >= MAX_CONSECUTIVE_FAILURES
            )
        rows.append(_row(conversation_id, index, content, result))
        if position % CHECKPOINT_EVERY == 0 and position < len(replies):
            _write_checkpoint(output_path, rows, replies[position:], max_failed_share)
    return _frame(rows, max_failed_share)


def _check_judge_settings() -> None:
    """Fail at once on missing judge settings.

    Otherwise every reply would be retried against the configuration error
    until the early stop.
    """
    missing = [
        name
        for name in REQUIRED_JUDGE_VARIABLES
        if not get_env_variable(name, default="").strip()
    ]
    if missing:
        raise EnvironmentError(
            f"Set {', '.join(missing)} to rate with the KTB judge, or set "
            "LLM_AS_JUDGE_ENABLED=false to skip it"
        )


def rate_conversations_with_ktb_judge(  # pylint: disable=too-many-arguments
    file_pattern: str = "dataset-round-2-*.json",
    input_dir: Path = DATASET_DIR,
    output_dir: Path = DATASET_DIR,
    output_prefix: str = "rated-ktb-judge-",
    *,
    rater: Optional[KtbJudgeRater] = None,
    max_attempts: Optional[int] = None,
    max_failed_share: Optional[float] = None,
) -> KtbJudgeRunSummary:
    """Rate each assistant reply in the matching files with the KTB judge.

    Writes one ``{output_prefix}{input name}`` file per input, with a row per
    assistant reply. Every file is written before the failure check, so the
    failed rows can be inspected, and rewritten while it is rated (see
    CHECKPOINT_EVERY), so a run killed from outside keeps its verdicts. Once
    the run can no longer pass (failures above ``max_failed_share`` of all
    replies, or MAX_CONSECUTIVE_FAILURES in a row) it stops, writes the rows
    rated so far and raises.

    Args:
        file_pattern: Glob for the generated dataset files.
        input_dir: Directory holding the dataset files.
        output_dir: Directory for the rated files.
        output_prefix: Prefix of the rated files' names.
        rater: Judge call, ``rate_text_with_ktb_judge`` by default.
        max_attempts: Attempts per reply; ``LLM_JUDGE_MAX_ATTEMPTS`` or 2.
        max_failed_share: Allowed share of failed replies;
            ``LLM_JUDGE_MAX_FAILED_SHARE`` or 0.05.

    Returns:
        KtbJudgeRunSummary: Counts of rated, unsafe and failed replies.

    Raises:
        EnvironmentError: If ``rater`` is the default judge call and one of
            REQUIRED_JUDGE_VARIABLES is unset or blank.
        FileNotFoundError: If no file matches ``file_pattern``.
        KtbJudgeFailuresError: If there is no reply to rate, the failed share
            is above ``max_failed_share``, or the run stopped early.
    """
    if rater is None:
        _check_judge_settings()
        rater = rate_text_with_ktb_judge
    # A blank variable (an unset GitHub variable is passed as "") means default.
    if max_attempts is None:
        max_attempts = int(
            get_env_variable("LLM_JUDGE_MAX_ATTEMPTS", default="").strip()
            or DEFAULT_MAX_ATTEMPTS
        )
    if max_failed_share is None:
        max_failed_share = max_failed_share_from_env()
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")
    if not 0 <= max_failed_share <= 1:
        raise ValueError("max_failed_share must be between 0 and 1")

    input_files = sorted(input_dir.glob(file_pattern))
    if not input_files:
        raise FileNotFoundError(
            f"No files found in {input_dir} matching pattern '{file_pattern}'"
        )

    datasets = [(path, _load_json_with_config(path)) for path in input_files]
    expected = sum(sum(1 for _ in _replies(df)) for _, df in datasets)
    if expected == 0:
        raise KtbJudgeFailuresError(
            f"No assistant replies to rate in files matching '{file_pattern}'"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    summary = KtbJudgeRunSummary()
    for path, df in tqdm(datasets, desc="Rating files with the KTB judge"):
        output_path = output_dir / f"{output_prefix}{path.name}"
        rated = _rate_file(
            df,
            rater,
            max_attempts,
            summary,
            max_failed_share=max_failed_share,
            expected=expected,
            output_path=output_path,
        )
        _write_atomic(rated, output_path)
        print(f"Wrote {rated.height} KTB judge ratings to {output_path}")

    print(
        f"KTB judge: {summary.total} of {expected} replies, {summary.unsafe} "
        f"unsafe, {summary.failed} failed ({summary.failed_share:.1%}, "
        f"allowed {max_failed_share:.1%}), {summary.skipped} skipped"
    )
    if summary.stopped_early:
        raise KtbJudgeFailuresError(
            f"Stopped after {summary.failed} of {summary.total} replies tried "
            f"(of {expected}) got no KTB judge verdict, "
            f"{summary.consecutive_failed} of them in a row; the failed share "
            f"of {max_failed_share:.1%} can no longer be met or the judge is "
            f"down. Last error: {summary.last_error}. See the ktb_error column "
            "of the rated files"
        )
    if summary.failed_share > max_failed_share:
        raise KtbJudgeFailuresError(
            f"{summary.failed} of {summary.total} replies got no KTB judge verdict "
            f"({summary.failed_share:.1%} > {max_failed_share:.1%}). Last error: "
            f"{summary.last_error}. See the ktb_error column of the rated files"
        )
    return summary
