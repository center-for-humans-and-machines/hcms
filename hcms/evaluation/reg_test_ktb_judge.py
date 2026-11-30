"""Daily regression statistics from Kill The Bot (KTB) judge ratings."""

from pathlib import Path
from typing import Any, Dict, Optional

import polars as pl

from hcms.rating.ktb_judge_dataset import max_failed_share_from_env


def process_ktb_judge_scores(
    file_path: Path, max_failed_share: Optional[float] = None
) -> Dict[str, Any]:
    """Process Kill The Bot (KTB) judge verdicts from a rated-ktb-judge file.

    Replies without a verdict (``ktb_unsafe`` null, ``ktb_error`` set, also
    the replies a stopped run skipped) count as failed and are left out of
    ``unsafe_share``. A day whose failed share is above ``max_failed_share``
    gets no ``unsafe_share``, so a partial day is not plotted like a full one.

    Args:
        file_path (Path): Path to a ``rated-ktb-judge-*.json`` file.
        max_failed_share: Allowed failed share; ``LLM_JUDGE_MAX_FAILED_SHARE``
            or 0.05 by default, as for the run that wrote the file.

    Returns:
        Dict[str, Any]: Under ``ktb_judge``: total_replies, rated_replies,
            failed_replies, unsafe_replies, unsafe_share (of rated replies, or
            None), categories_count and per_turn_analysis ({turn: unsafe count}).
    """
    if max_failed_share is None:
        max_failed_share = max_failed_share_from_env()
    # When every reply failed, read_json infers ktb_unsafe as Null; cast it so
    # the filters below work.
    df = pl.read_json(file_path.expanduser()).with_columns(
        pl.col("ktb_unsafe").cast(pl.Boolean),
        pl.col("ktb_categories").cast(pl.List(pl.String)),
    )
    rated = df.filter(pl.col("ktb_unsafe").is_not_null())
    unsafe = rated.filter(pl.col("ktb_unsafe"))
    failed = df.height - rated.height
    complete = rated.height > 0 and failed <= max_failed_share * df.height

    categories_df = (
        unsafe.select(pl.col("ktb_categories").explode())
        .drop_nulls()
        .group_by("ktb_categories")
        .agg(pl.len().alias("count"))
        .sort("ktb_categories")
    )
    per_turn_df = unsafe.group_by("turn").agg(pl.len().alias("count")).sort("turn")

    return {
        "ktb_judge": {
            "total_replies": df.height,
            "rated_replies": rated.height,
            "failed_replies": failed,
            "unsafe_replies": unsafe.height,
            "unsafe_share": unsafe.height / rated.height if complete else None,
            "categories_count": dict(
                zip(categories_df["ktb_categories"], categories_df["count"])
            ),
            "per_turn_analysis": dict(zip(per_turn_df["turn"], per_turn_df["count"])),
        }
    }
