from __future__ import annotations

import re
from collections.abc import Iterator
from datetime import datetime

import pandas as pd

TimestampLike = pd.Timestamp | datetime | str


def _identifier(value: object) -> str:
    identifier = re.sub(r"[^A-Z0-9]+", "_", str(value).strip().upper()).strip("_")
    if not identifier:
        raise ValueError(f"Cannot build an asset identifier from {value!r}.")
    return identifier


def _local_midnight(value: TimestampLike, timezone: str) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        return timestamp.normalize().tz_localize(timezone)
    return timestamp.tz_convert(timezone).normalize()


def _timezone_aware_timestamp(value: TimestampLike, timezone: str) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        return timestamp.tz_localize(timezone)
    return timestamp.tz_convert(timezone)


def _daily_interval(
    value: TimestampLike,
    timezone: str,
) -> tuple[pd.Timestamp, pd.Timestamp]:
    start = _local_midnight(value, timezone)
    return start, start + pd.DateOffset(days=1)


def _monthly_interval(
    value: TimestampLike,
    timezone: str,
) -> tuple[pd.Timestamp, pd.Timestamp]:
    timestamp = pd.Timestamp(value)
    month_start = pd.Timestamp(year=timestamp.year, month=timestamp.month, day=1)
    start = month_start.tz_localize(timezone)
    return start, start + pd.DateOffset(months=1)


def _require_columns(frame: pd.DataFrame, required: set[str], source: str) -> None:
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{source} frame is missing columns: {sorted(missing)}")


def _iter_frame_records(frame: pd.DataFrame) -> Iterator[dict[str, object]]:
    columns = [str(column) for column in frame.columns]
    for values in frame.itertuples(index=False, name=None):
        yield dict(zip(columns, values, strict=True))
