from __future__ import annotations

import pandas as pd

from quant_core.market.converters.common import (
    TimestampLike,
    _daily_interval,
    _identifier,
    _iter_frame_records,
    _monthly_interval,
    _require_columns,
    _timezone_aware_timestamp,
)
from quant_core.market.types import Bar

FINRA_SHORT_SALE_VALUE_COLUMNS = (
    "total_par_quantity",
    "short_par_quantity",
    "short_exempt_par_quantity",
)
FINRA_MARGIN_METADATA_COLUMNS = {
    "reference_month",
    "historical_available_on_or_after",
    "definition_period",
}


def finra_short_sale_frame_to_bars(
    frame: pd.DataFrame,
    *,
    known_time: TimestampLike | None = None,
    known_time_column: str | None = None,
    timezone: str = "America/New_York",
) -> list[Bar]:
    """Aggregate FINRA short-sale facilities and convert each quantity to a Bar."""
    if known_time is not None and known_time_column is not None:
        raise ValueError("Provide either known_time or known_time_column, not both.")
    if known_time is None and known_time_column is None:
        raise ValueError(
            "FINRA short-sale conversion requires a known publication time."
        )

    aliases = {
        "tradeReportDate": "trade_date",
        "yyyymmdd": "trade_date",
        "securitiesInformationProcessorSymbolIdentifier": "symbol",
        "totalParQuantity": "total_par_quantity",
        "shortParQuantity": "short_par_quantity",
        "shortExemptParQuantity": "short_exempt_par_quantity",
    }
    normalized = frame.rename(columns=aliases).copy()
    required = {"trade_date", "symbol", *FINRA_SHORT_SALE_VALUE_COLUMNS}
    if known_time_column is not None:
        required.add(known_time_column)
    _require_columns(normalized, required, "FINRA short-sale")

    for column in FINRA_SHORT_SALE_VALUE_COLUMNS:
        normalized[column] = pd.to_numeric(normalized[column], errors="raise")
    if known_time_column is None:
        normalized["_known_time"] = known_time
    else:
        normalized["_known_time"] = normalized[known_time_column]

    bars: list[Bar] = []
    for (trade_date, symbol), rows in normalized.groupby(
        ["trade_date", "symbol"],
        sort=True,
        dropna=False,
    ):
        publication_times = rows["_known_time"].drop_duplicates()
        if len(publication_times) != 1:
            raise ValueError(
                "FINRA short-sale rows for one symbol/date must share one known time: "
                f"trade_date={trade_date!r}, symbol={symbol!r}."
            )
        start, end = _daily_interval(trade_date, timezone)
        group = f"FINRA_SHORT_SALE_{_identifier(symbol)}"
        publication_time = _timezone_aware_timestamp(
            publication_times.iloc[0],
            timezone,
        )
        for column in FINRA_SHORT_SALE_VALUE_COLUMNS:
            bars.append(
                Bar(
                    asset=f"{group}_{_identifier(column)}",
                    group=group,
                    start=start,
                    end=end,
                    known_time=publication_time,
                    value=float(rows[column].sum()),
                )
            )
    return bars


def finra_margin_statistics_frame_to_bars(
    frame: pd.DataFrame,
    *,
    timezone: str = "America/New_York",
    known_time_column: str = "historical_available_on_or_after",
) -> list[Bar]:
    """Convert FINRA monthly margin statistics into one Bar per statistic."""
    _require_columns(
        frame,
        {"reference_month", known_time_column},
        "FINRA margin statistics",
    )
    value_columns = [
        column
        for column in frame.columns
        if column not in FINRA_MARGIN_METADATA_COLUMNS and column != known_time_column
    ]
    if not value_columns:
        raise ValueError("FINRA margin statistics frame has no value columns.")

    bars: list[Bar] = []
    group = "FINRA_MARGIN"
    for row in _iter_frame_records(frame):
        start, end = _monthly_interval(row["reference_month"], timezone)
        publication_time = _timezone_aware_timestamp(row[known_time_column], timezone)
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
                    known_time=publication_time,
                    value=float(value),
                )
            )
    return bars
