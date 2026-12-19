from __future__ import annotations

import pandas as pd

from quant_core.market.converters.common import (
    _daily_interval,
    _identifier,
    _iter_frame_records,
    _require_columns,
    _timezone_aware_timestamp,
)
from quant_core.market.types import Bar


def fredmd_frame_to_bars(
    frame: pd.DataFrame,
    *,
    value_column: str = "value_percent",
    known_time_column: str = "historical_available_on_or_after",
    timezone: str = "America/New_York",
) -> list[Bar]:
    """Convert long-form FRED-MD observations into one daily Bar per series."""
    _require_columns(
        frame,
        {"observation_date", "series_id", value_column, known_time_column},
        "FRED-MD",
    )

    bars: list[Bar] = []
    group = "FREDMD_BOND"
    for row in _iter_frame_records(frame):
        value = pd.to_numeric(row[value_column], errors="coerce")
        if pd.isna(value):
            continue
        start, end = _daily_interval(row["observation_date"], timezone)
        bars.append(
            Bar(
                asset=f"FREDMD_{_identifier(row['series_id'])}",
                group=group,
                start=start,
                end=end,
                known_time=_timezone_aware_timestamp(
                    row[known_time_column],
                    timezone,
                ),
                value=float(value),
            )
        )
    return bars
