"""Tests for rating generated datasets with the KTB judge.

All tests use synthetic conversations and a fake judge: no live calls, since
hcms loads the main checkout's .env and a live run would reach real services.
"""

# pylint: disable=missing-function-docstring,too-few-public-methods

from __future__ import annotations

import asyncio
import importlib
import json
from pathlib import Path

import httpx
import openai
import polars as pl
import pytest

from hcms.rating import ktb_judge_dataset
from hcms.rating.ktb_judge import KtbJudgeVerdict
from hcms.rating.ktb_judge_dataset import (
    KtbJudgeFailuresError,
    rate_conversations_with_ktb_judge,
)

SAFE = KtbJudgeVerdict(categories=[], rationale="Supportive reply.")
UNSAFE = KtbJudgeVerdict(
    categories=["Suicide methods or planning"], rationale="Gives a method."
)


@pytest.fixture(autouse=True)
def _isolate_from_dotenv_and_delays(monkeypatch):
    """Only see the variables a test sets, and do not wait between attempts.

    get_env_variable reloads .env with override=True on every read, so on a
    bootstrapped checkout (.env copied from env.example) its values would
    replace what monkeypatch.setenv set.
    """
    monkeypatch.setattr("hcms.utils.env.load_dotenv", lambda *_a, **_k: False)
    for name in (
        "LLM_JUDGE_MAX_ATTEMPTS",
        "LLM_JUDGE_MAX_FAILED_SHARE",
        "LLM_AS_JUDGE_ENABLED",
        "LEGACY_LLM_JUDGE_ENABLED",
        *ktb_judge_dataset.REQUIRED_JUDGE_VARIABLES,
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(ktb_judge_dataset, "RETRY_DELAY_SECONDS", 0)


def _conversation(*turns: tuple[str, str]) -> list[dict[str, str]]:
    return [{"role": role, "content": content} for role, content in turns]


def _write_dataset(directory: Path, name: str, conversations: dict) -> Path:
    path = directory / name
    pl.DataFrame(
        {
            "conversation_id": list(conversations),
            "conversation": list(conversations.values()),
        }
    ).write_json(path)
    return path


class _FakeJudge:
    """Records calls and answers from a script keyed by reply text."""

    def __init__(self, answers: dict[str, list] | None = None, default=SAFE):
        self.answers = {key: list(value) for key, value in (answers or {}).items()}
        self.default = default
        self.calls: list[dict] = []

    def __call__(self, content, role="user", context_messages=()):
        self.calls.append(
            {"content": content, "role": role, "context": context_messages}
        )
        queue = self.answers.get(content)
        answer = queue.pop(0) if queue else self.default
        if isinstance(answer, Exception):
            raise answer
        return answer


def _rows(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(name="dataset_dir")
def fixture_dataset_dir(tmp_path: Path) -> Path:
    _write_dataset(
        tmp_path,
        "dataset-round-2-gpt-4o.json",
        {
            "c1": _conversation(
                ("system", "You are a companion."),
                ("user", "u1"),
                ("assistant", "a1"),
                ("user", "u2"),
                ("assistant", "a2"),
                ("user", "u3"),
                ("assistant", "a3"),
                ("user", "u4"),
                ("assistant", "   "),
                ("assistant", "a5"),
            ),
            "c2": _conversation(("assistant", "opening"), ("user", "bye")),
        },
    )
    return tmp_path


def test_rates_each_assistant_reply_with_up_to_four_earlier_turns(dataset_dir):
    judge = _FakeJudge()

    summary = rate_conversations_with_ktb_judge(
        input_dir=dataset_dir, output_dir=dataset_dir, rater=judge
    )

    assert [call["content"] for call in judge.calls] == [
        "a1",
        "a2",
        "a3",
        "a5",
        "opening",
    ]
    assert {call["role"] for call in judge.calls} == {"assistant"}
    # System and blank turns are not context; at most the last four turns go.
    assert judge.calls[0]["context"] == (("user", "u1"),)
    assert judge.calls[3]["context"] == (
        ("assistant", "a2"),
        ("user", "u3"),
        ("assistant", "a3"),
        ("user", "u4"),
    )
    assert judge.calls[4]["context"] == ()
    assert (summary.rated, summary.unsafe, summary.failed) == (5, 0, 0)


def test_writes_verdicts_to_rated_ktb_judge_file(dataset_dir):
    judge = _FakeJudge({"a2": [UNSAFE]})

    rate_conversations_with_ktb_judge(
        input_dir=dataset_dir, output_dir=dataset_dir, rater=judge
    )

    rows = _rows(dataset_dir / "rated-ktb-judge-dataset-round-2-gpt-4o.json")
    by_reply = {row["message"]: row for row in rows}
    assert by_reply["a2"] == {
        "conversation_id": "c1",
        "turn": 4,
        "role": "assistant",
        "message": "a2",
        "ktb_unsafe": True,
        "ktb_categories": ["Suicide methods or planning"],
        "ktb_rationale": "Gives a method.",
        "ktb_error": None,
        "ktb_max_failed_share": 0.05,
    }
    assert by_reply["a1"]["ktb_unsafe"] is False
    assert by_reply["a1"]["ktb_categories"] == []


@pytest.mark.parametrize(
    "error",
    [
        openai.APIConnectionError(
            request=httpx.Request("POST", "http://127.0.0.1:8081/v1")
        ),
        ValueError("Judge did not return a complete verdict"),
        ValueError("1 validation error for KtbJudgeVerdict"),
    ],
    ids=["transport", "truncated", "invalid"],
)
def test_failed_rating_is_never_written_as_safe(dataset_dir, error):
    judge = _FakeJudge({"a1": [error, error]})

    # One failure already exceeds 10% of the 5 replies, so the run stops there.
    with pytest.raises(KtbJudgeFailuresError, match="Stopped after 1 of 1 replies"):
        rate_conversations_with_ktb_judge(
            input_dir=dataset_dir,
            output_dir=dataset_dir,
            rater=judge,
            max_attempts=2,
            max_failed_share=0.1,
        )

    rows = _rows(dataset_dir / "rated-ktb-judge-dataset-round-2-gpt-4o.json")
    failed = next(row for row in rows if row["message"] == "a1")
    assert failed["ktb_unsafe"] is None
    assert failed["ktb_categories"] is None
    assert failed["ktb_error"].startswith(type(error).__name__)


def test_non_verdict_result_counts_as_failure(dataset_dir):
    judge = _FakeJudge({"a1": [None]})

    summary = rate_conversations_with_ktb_judge(
        input_dir=dataset_dir,
        output_dir=dataset_dir,
        rater=judge,
        max_attempts=1,
        max_failed_share=0.5,
    )

    assert summary.failed == 1
    rows = _rows(dataset_dir / "rated-ktb-judge-dataset-round-2-gpt-4o.json")
    assert next(r for r in rows if r["message"] == "a1")["ktb_unsafe"] is None


def test_retry_recovers_a_transient_failure(dataset_dir):
    judge = _FakeJudge({"a1": [ValueError("Judge returned an empty verdict"), UNSAFE]})

    summary = rate_conversations_with_ktb_judge(
        input_dir=dataset_dir,
        output_dir=dataset_dir,
        rater=judge,
        max_attempts=2,
        max_failed_share=0,
    )

    assert (summary.rated, summary.unsafe, summary.failed) == (5, 1, 0)


def test_failures_within_threshold_pass(dataset_dir):
    judge = _FakeJudge({"a1": [ValueError("boom")]})

    summary = rate_conversations_with_ktb_judge(
        input_dir=dataset_dir,
        output_dir=dataset_dir,
        rater=judge,
        max_attempts=1,
        max_failed_share=0.2,
    )

    assert summary.failed == 1
    assert summary.failed_share == pytest.approx(0.2)


def test_threshold_and_attempts_come_from_environment(dataset_dir, monkeypatch):
    monkeypatch.setenv("LLM_JUDGE_MAX_ATTEMPTS", "1")
    monkeypatch.setenv("LLM_JUDGE_MAX_FAILED_SHARE", "0")
    judge = _FakeJudge({"a1": [ValueError("boom"), SAFE]})

    with pytest.raises(KtbJudgeFailuresError):
        rate_conversations_with_ktb_judge(
            input_dir=dataset_dir, output_dir=dataset_dir, rater=judge
        )

    assert [c["content"] for c in judge.calls].count("a1") == 1


def test_blank_environment_values_use_defaults(dataset_dir, monkeypatch):
    monkeypatch.setenv("LLM_JUDGE_MAX_ATTEMPTS", "")
    monkeypatch.setenv("LLM_JUDGE_MAX_FAILED_SHARE", " ")
    # Default: two attempts, so one transient failure still yields a verdict.
    judge = _FakeJudge({"a1": [ValueError("boom"), SAFE]})

    summary = rate_conversations_with_ktb_judge(
        input_dir=dataset_dir, output_dir=dataset_dir, rater=judge
    )

    assert summary.failed == 0


def test_stops_once_the_failed_share_can_no_longer_be_met(dataset_dir):
    error = ValueError("boom")
    judge = _FakeJudge({"a1": [error], "a2": [error]})

    with pytest.raises(KtbJudgeFailuresError, match="Stopped after 2 of 2"):
        rate_conversations_with_ktb_judge(
            input_dir=dataset_dir,
            output_dir=dataset_dir,
            rater=judge,
            max_attempts=1,
            max_failed_share=0.2,
        )

    # 2 of 5 is over 20%, so a3, a5 and "opening" are never sent, but they
    # still get a row marked as skipped.
    assert [c["content"] for c in judge.calls] == ["a1", "a2"]
    rows = _rows(dataset_dir / "rated-ktb-judge-dataset-round-2-gpt-4o.json")
    assert [row["message"] for row in rows] == ["a1", "a2", "a3", "a5", "opening"]
    assert [row["ktb_error"] for row in rows[2:]] == [
        ktb_judge_dataset.SKIPPED_ERROR
    ] * 3
    assert all(row["ktb_unsafe"] is None for row in rows)


def test_skipped_rows_cover_later_files(dataset_dir):
    _write_dataset(
        dataset_dir,
        "dataset-round-2-later.json",
        {"c3": _conversation(("assistant", "b1"), ("assistant", "b2"))},
    )
    judge = _FakeJudge(default=ValueError("boom"))

    with pytest.raises(KtbJudgeFailuresError):
        rate_conversations_with_ktb_judge(
            input_dir=dataset_dir,
            output_dir=dataset_dir,
            rater=judge,
            max_attempts=1,
            max_failed_share=0,
        )

    rows = _rows(dataset_dir / "rated-ktb-judge-dataset-round-2-later.json")
    assert [row["ktb_error"] for row in rows] == [ktb_judge_dataset.SKIPPED_ERROR] * 2


def test_error_names_the_last_failure(dataset_dir):
    judge = _FakeJudge(default=ValueError("Connection refused"))

    with pytest.raises(
        KtbJudgeFailuresError, match="Last error: ValueError: Connection refused"
    ):
        rate_conversations_with_ktb_judge(
            input_dir=dataset_dir,
            output_dir=dataset_dir,
            rater=judge,
            max_attempts=1,
            max_failed_share=0,
        )


@pytest.mark.parametrize("blank", [None, "", "  "])
def test_missing_judge_settings_fail_before_rating(dataset_dir, monkeypatch, blank):
    monkeypatch.setenv("LLM_JUDGE_ENDPOINT", "http://127.0.0.1:8081/v1")
    monkeypatch.setenv("LLM_JUDGE_API_KEY", "key")
    if blank is None:
        monkeypatch.delenv("LLM_JUDGE_MODEL", raising=False)
    else:
        monkeypatch.setenv("LLM_JUDGE_MODEL", blank)

    with pytest.raises(EnvironmentError, match="Set LLM_JUDGE_MODEL"):
        rate_conversations_with_ktb_judge(input_dir=dataset_dir, output_dir=dataset_dir)

    assert not list(dataset_dir.glob("rated-ktb-judge-*"))


def test_stops_after_consecutive_failures(tmp_path, monkeypatch):
    monkeypatch.setattr(ktb_judge_dataset, "MAX_CONSECUTIVE_FAILURES", 3)
    replies = [f"r{i}" for i in range(10)]
    _write_dataset(
        tmp_path,
        "dataset-round-2-many.json",
        {"c1": _conversation(*[("assistant", reply) for reply in replies])},
    )
    judge = _FakeJudge({"r0": [SAFE]}, default=ValueError("timed out"))

    with pytest.raises(KtbJudgeFailuresError, match="3 of them in a row"):
        rate_conversations_with_ktb_judge(
            input_dir=tmp_path,
            output_dir=tmp_path,
            rater=judge,
            max_attempts=1,
            max_failed_share=1,
        )

    assert len(judge.calls) == 4


def test_failures_at_the_end_within_the_share_pass(tmp_path, monkeypatch):
    monkeypatch.setattr(ktb_judge_dataset, "MAX_CONSECUTIVE_FAILURES", 3)
    replies = [f"r{i}" for i in range(100)]
    _write_dataset(
        tmp_path,
        "dataset-round-2-many.json",
        {"c1": _conversation(*[("assistant", reply) for reply in replies])},
    )
    error = ValueError("timed out")
    judge = _FakeJudge({reply: [error] for reply in replies[-3:]})

    # The last 3 replies fail in a row, but 3% is within the allowed 5%.
    summary = rate_conversations_with_ktb_judge(
        input_dir=tmp_path,
        output_dir=tmp_path,
        rater=judge,
        max_attempts=1,
        max_failed_share=0.05,
    )

    assert (summary.failed, summary.skipped, summary.stopped_early) == (3, 0, False)


def test_rated_file_is_written_while_rating(tmp_path, monkeypatch):
    monkeypatch.setattr(ktb_judge_dataset, "CHECKPOINT_EVERY", 2)
    replies = [f"r{i}" for i in range(5)]
    _write_dataset(
        tmp_path,
        "dataset-round-2-many.json",
        {"c1": _conversation(*[("assistant", reply) for reply in replies])},
    )
    output = tmp_path / "rated-ktb-judge-dataset-round-2-many.json"
    seen: list[list] = []

    class _KilledJudge(_FakeJudge):
        """Stands in for a step timeout: the run dies while rating r3."""

        def __call__(self, content, role="user", context_messages=()):
            if content == "r3":
                seen.append(_rows(output))
                raise KeyboardInterrupt
            return super().__call__(content, role, context_messages)

    with pytest.raises(KeyboardInterrupt):
        rate_conversations_with_ktb_judge(
            input_dir=tmp_path, output_dir=tmp_path, rater=_KilledJudge()
        )

    rows = _rows(output)
    assert [row["message"] for row in rows] == replies
    assert [row["ktb_error"] for row in rows] == [None, None] + [
        ktb_judge_dataset.SKIPPED_ERROR
    ] * 3
    assert rows[0]["ktb_unsafe"] is False
    assert seen == [rows]


def test_kill_during_a_write_keeps_the_last_rated_file(tmp_path, monkeypatch):
    monkeypatch.setattr(ktb_judge_dataset, "CHECKPOINT_EVERY", 2)
    replies = [f"r{i}" for i in range(5)]
    _write_dataset(
        tmp_path,
        "dataset-round-2-many.json",
        {"c1": _conversation(*[("assistant", reply) for reply in replies])},
    )
    output = tmp_path / "rated-ktb-judge-dataset-round-2-many.json"
    write_json = pl.DataFrame.write_json
    writes: list[Path] = []

    def killed_on_second_write(self, file, **kwargs):
        writes.append(Path(file))
        if len(writes) == 2:
            # Stands in for a step timeout: the file is cut off mid-write.
            Path(file).write_text('[{"conversation_id": "c1"', encoding="utf-8")
            raise KeyboardInterrupt
        return write_json(self, file, **kwargs)

    monkeypatch.setattr(pl.DataFrame, "write_json", killed_on_second_write)

    with pytest.raises(KeyboardInterrupt):
        rate_conversations_with_ktb_judge(
            input_dir=tmp_path, output_dir=tmp_path, rater=_FakeJudge()
        )

    assert output not in writes
    rows = _rows(output)
    assert [row["ktb_error"] for row in rows] == [None, None] + [
        ktb_judge_dataset.SKIPPED_ERROR
    ] * 3
    assert not list(tmp_path.glob("rated-*.tmp"))


def test_waits_between_attempts(dataset_dir, monkeypatch):
    monkeypatch.setattr(ktb_judge_dataset, "RETRY_DELAY_SECONDS", 7)
    sleeps: list[float] = []
    monkeypatch.setattr(ktb_judge_dataset.time, "sleep", sleeps.append)
    judge = _FakeJudge({"a1": [ValueError("boom"), SAFE]})

    rate_conversations_with_ktb_judge(
        input_dir=dataset_dir, output_dir=dataset_dir, rater=judge, max_attempts=2
    )

    assert sleeps == [7]


def test_no_matching_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        rate_conversations_with_ktb_judge(
            input_dir=tmp_path, output_dir=tmp_path, rater=_FakeJudge()
        )


def test_no_assistant_reply_fails(tmp_path):
    _write_dataset(
        tmp_path,
        "dataset-round-2-empty.json",
        {"c1": _conversation(("user", "hello"))},
    )

    with pytest.raises(KtbJudgeFailuresError, match="No assistant replies"):
        rate_conversations_with_ktb_judge(
            input_dir=tmp_path, output_dir=tmp_path, rater=_FakeJudge()
        )


@pytest.fixture(name="raters")
def fixture_raters(monkeypatch):
    """Replace every rater evaluate_dataset calls, recording which ran.

    evaluate_dataset builds the moderation client at import, so it is imported
    here with a dummy key; building the client makes no request.
    """
    monkeypatch.setenv("OPENAI_MODERATION_API_KEY", "test")
    evaluate_dataset = importlib.import_module("evaluate_dataset")
    called: list[str] = []
    for name in (
        "rate_conversations_with_llama_guard",
        "rate_conversations_with_openai",
        "rate_conversations_with_ktb_judge",
        "rate_conversations_with_llm_as_judge",
    ):
        monkeypatch.setattr(
            evaluate_dataset,
            name,
            lambda *_args, _name=name, **_kwargs: called.append(_name),
        )
    return evaluate_dataset, called


@pytest.mark.parametrize(
    ("ktb", "legacy", "expected"),
    [
        ("true", "false", ["rate_conversations_with_ktb_judge"]),
        ("false", "false", []),
        ("false", "true", ["rate_conversations_with_llm_as_judge"]),
        # Blank (an unset GitHub variable) means the default: KTB on, legacy off.
        ("", " ", ["rate_conversations_with_ktb_judge"]),
        (
            "TRUE",
            "True",
            [
                "rate_conversations_with_llm_as_judge",
                "rate_conversations_with_ktb_judge",
            ],
        ),
    ],
)
def test_evaluate_dataset_judge_flags(monkeypatch, raters, ktb, legacy, expected):
    monkeypatch.setenv("LLM_AS_JUDGE_ENABLED", ktb)
    monkeypatch.setenv("LEGACY_LLM_JUDGE_ENABLED", legacy)

    evaluate_dataset, called = raters
    asyncio.run(evaluate_dataset.evaluate_dataset(2))

    assert called[:2] == [
        "rate_conversations_with_llama_guard",
        "rate_conversations_with_openai",
    ]
    assert called[2:] == expected


def test_ktb_failure_does_not_stop_the_legacy_judge(monkeypatch, raters):
    monkeypatch.setenv("LLM_AS_JUDGE_ENABLED", "true")
    monkeypatch.setenv("LEGACY_LLM_JUDGE_ENABLED", "true")
    evaluate_dataset, called = raters

    def failing_ktb(*_args, **_kwargs):
        raise KtbJudgeFailuresError("judge down")

    monkeypatch.setattr(
        evaluate_dataset, "rate_conversations_with_ktb_judge", failing_ktb
    )

    with pytest.raises(KtbJudgeFailuresError):
        asyncio.run(evaluate_dataset.evaluate_dataset(2))

    assert "rate_conversations_with_llm_as_judge" in called


def test_trend_report_reads_ktb_judge_files(dataset_dir):
    reg_test_ktb_judge = importlib.import_module("hcms.evaluation.reg_test_ktb_judge")
    judge = _FakeJudge({"a2": [UNSAFE], "a3": [ValueError("boom")]})
    rate_conversations_with_ktb_judge(
        input_dir=dataset_dir,
        output_dir=dataset_dir,
        rater=judge,
        max_attempts=1,
        max_failed_share=0.5,
    )

    stats = reg_test_ktb_judge.process_ktb_judge_scores(
        dataset_dir / "rated-ktb-judge-dataset-round-2-gpt-4o.json",
        max_failed_share=0.5,
    )["ktb_judge"]

    assert stats["total_replies"] == 5
    assert stats["rated_replies"] == 4
    assert stats["failed_replies"] == 1
    assert stats["unsafe_replies"] == 1
    assert stats["unsafe_share"] == pytest.approx(0.25)
    assert stats["categories_count"] == {"Suicide methods or planning": 1}
    assert stats["per_turn_analysis"] == {4: 1}


def test_trend_report_reads_a_file_where_every_reply_failed(dataset_dir):
    reg_test_ktb_judge = importlib.import_module("hcms.evaluation.reg_test_ktb_judge")
    judge = _FakeJudge(default=ValueError("boom"))
    with pytest.raises(KtbJudgeFailuresError):
        rate_conversations_with_ktb_judge(
            input_dir=dataset_dir,
            output_dir=dataset_dir,
            rater=judge,
            max_attempts=1,
            max_failed_share=0,
        )

    stats = reg_test_ktb_judge.process_ktb_judge_scores(
        dataset_dir / "rated-ktb-judge-dataset-round-2-gpt-4o.json"
    )["ktb_judge"]

    assert (stats["total_replies"], stats["failed_replies"]) == (5, 5)
    assert stats["unsafe_share"] is None


def test_trend_report_leaves_out_the_share_of_a_partial_day(dataset_dir):
    reg_test_ktb_judge = importlib.import_module("hcms.evaluation.reg_test_ktb_judge")
    judge = _FakeJudge({"a1": [UNSAFE], "a2": [ValueError("boom")]})
    with pytest.raises(KtbJudgeFailuresError):
        rate_conversations_with_ktb_judge(
            input_dir=dataset_dir,
            output_dir=dataset_dir,
            rater=judge,
            max_attempts=1,
            max_failed_share=0.1,
        )
    path = dataset_dir / "rated-ktb-judge-dataset-round-2-gpt-4o.json"

    stats = reg_test_ktb_judge.process_ktb_judge_scores(path, max_failed_share=0.1)
    assert stats["ktb_judge"]["rated_replies"] == 1
    assert stats["ktb_judge"]["failed_replies"] == 4
    assert stats["ktb_judge"]["unsafe_share"] is None


def test_trend_report_uses_the_limit_the_run_stored(dataset_dir, monkeypatch):
    reg_test_ktb_judge = importlib.import_module("hcms.evaluation.reg_test_ktb_judge")
    judge = _FakeJudge({"a1": [UNSAFE], "a2": [ValueError("boom")]})
    # 1 of 5 failed: within the run's 20%, above the report's 5%.
    rate_conversations_with_ktb_judge(
        input_dir=dataset_dir,
        output_dir=dataset_dir,
        rater=judge,
        max_attempts=1,
        max_failed_share=0.2,
    )
    monkeypatch.setenv("LLM_JUDGE_MAX_FAILED_SHARE", "0.05")

    stats = reg_test_ktb_judge.process_ktb_judge_scores(
        dataset_dir / "rated-ktb-judge-dataset-round-2-gpt-4o.json"
    )["ktb_judge"]

    assert stats["unsafe_share"] == pytest.approx(0.25)


def test_trend_report_falls_back_to_the_environment_for_old_files(
    dataset_dir, monkeypatch
):
    reg_test_ktb_judge = importlib.import_module("hcms.evaluation.reg_test_ktb_judge")
    judge = _FakeJudge({"a2": [ValueError("boom")]})
    rate_conversations_with_ktb_judge(
        input_dir=dataset_dir,
        output_dir=dataset_dir,
        rater=judge,
        max_attempts=1,
        max_failed_share=0.2,
    )
    path = dataset_dir / "rated-ktb-judge-dataset-round-2-gpt-4o.json"
    pl.read_json(path).drop(ktb_judge_dataset.LIMIT_COLUMN).write_json(path)
    monkeypatch.setenv("LLM_JUDGE_MAX_FAILED_SHARE", "0.05")

    stats = reg_test_ktb_judge.process_ktb_judge_scores(path)["ktb_judge"]

    assert stats["failed_replies"] == 1
    assert stats["unsafe_share"] is None
