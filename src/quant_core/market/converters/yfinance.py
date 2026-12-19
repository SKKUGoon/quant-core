from __future__ import annotations

import math

import pandas as pd

from quant_core.market.converters.common import (
    _daily_interval,
    _identifier,
    _iter_frame_records,
    _require_columns,
    _timezone_aware_timestamp,
)
from quant_core.market.types import Bar

YFINANCE_REQUIRED_VALUE_COLUMNS = ("open", "high", "low", "close")
YFINANCE_OPTIONAL_VALUE_COLUMNS = (
    "adj_close",
    "volume",
    "dividends",
    "stock_splits",
)


def yfinance_frame_to_bars(
    frame: pd.DataFrame,
    *,
    timezone: str = "America/New_York",
    known_time_column: str | None = None,
) -> list[Bar]:
    """Convert normalized YFinance daily rows into one Bar per numeric series."""
    _require_columns(
        frame,
        {"date", "symbol", *YFINANCE_REQUIRED_VALUE_COLUMNS},
        "YFinance",
    )
    if known_time_column is not None and known_time_column not in frame.columns:
        raise ValueError(
            f"YFinance frame is missing known-time column: {known_time_column}"
        )

    value_columns = [
        *YFINANCE_REQUIRED_VALUE_COLUMNS,
        *(
            column
            for column in YFINANCE_OPTIONAL_VALUE_COLUMNS
            if column in frame.columns
        ),
    ]
    bars: list[Bar] = []
    for row in _iter_frame_records(frame):
        start, end = _daily_interval(row["date"], timezone)
        known_time = (
            end
            if known_time_column is None
            else _timezone_aware_timestamp(row[known_time_column], timezone)
        )
        group = f"YFINANCE_{_identifier(row['symbol'])}"
        for column in value_columns:
            value = pd.to_numeric(row[column], errors="coerce")
            if pd.isna(value):
                continue
            bars.append(
                Bar(
                    asset=f"{group}_{_identifier(column)}",
                    group=group,
                    start=start,
                    end=end,
                    known_time=known_time,
                    value=float(value),
                )
            )
    return bars


def restore_as_traded_yfinance_prices(frame: pd.DataFrame) -> pd.DataFrame:
    """Undo Yahoo's split adjustment before applying explicit split events.

    Input must contain the complete split history through the downloaded cutoff.
    Close/OHLC and cash dividends are restored to their historical share basis;
    adjusted close remains unchanged for total-return benchmarks.
    """
    _require_columns(
        frame,
        {"symbol", "date", "open", "high", "low", "close", "dividends", "stock_splits"},
        "YFinance",
    )
    restored = []
    for symbol, rows in frame.groupby("symbol", sort=True):
        rows = rows.sort_values("date").copy()
        if rows["date"].duplicated().any():
            raise ValueError(f"Duplicate price dates for {symbol}.")
        splits = pd.to_numeric(rows["stock_splits"], errors="raise")
        if (
            splits.isna().any()
            or (splits < 0).any()
            or not splits.map(math.isfinite).all()
        ):
            raise ValueError("Split ratios must be finite and non-negative.")
        ratios = splits.where(splits > 0, 1.0)
        future_factor = ratios.iloc[::-1].cumprod().iloc[::-1] / ratios
        columns = ["open", "high", "low", "close", "dividends"]
        rows[columns] = rows[columns].multiply(future_factor, axis="index")
        restored.append(rows)
    if not restored:
        raise ValueError("YFinance frame is empty.")
    return pd.concat(restored, ignore_index=True)
