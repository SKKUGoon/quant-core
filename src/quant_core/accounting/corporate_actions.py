"""Normalized cash distributions; amounts use the ex-session, post-split share basis."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum

import pandas as pd


class DividendMode(StrEnum):
    STRICT = "strict_pay_date"
    EX_DATE_CASH = "ex_date_cash_approximation"


@dataclass(frozen=True)
class DividendEvent:
    event_id: str
    asset: str
    ex_date: pd.Timestamp
    pay_date: pd.Timestamp | None
    amount_per_share: float
    source: str = "user"


def normalize_dividend_events(
    events: Iterable[DividendEvent],
    sessions: pd.DatetimeIndex,
    assets: Iterable[str],
    mode: DividendMode = DividendMode.STRICT,
) -> tuple[DividendEvent, ...]:
    """Validate full events, retaining real non-trading payment dates."""
    mode = DividendMode(mode)
    normalized = []
    seen: set[str] = set()
    assets = set(assets)
    for event in events:
        if not event.event_id or event.event_id in seen:
            raise ValueError("Dividend event IDs must be non-empty and unique.")
        seen.add(event.event_id)
        if event.asset not in assets:
            raise ValueError("Dividend asset is not in the portfolio.")
        ex_date = pd.Timestamp(event.ex_date)
        if pd.isna(ex_date) or ex_date.tzinfo is None or ex_date not in sessions:
            raise ValueError("Dividend ex-date must be an exact allocation session.")
        if not math.isfinite(event.amount_per_share) or event.amount_per_share < 0:
            raise ValueError("Dividend amount must be finite and non-negative.")
        if mode == DividendMode.EX_DATE_CASH:
            pay_date = ex_date
        else:
            if event.pay_date is None:
                raise ValueError("Strict dividends require a pay-date.")
            pay_date = pd.Timestamp(event.pay_date)
            if pd.isna(pay_date) or pay_date.tzinfo is None or pay_date < ex_date:
                raise ValueError(
                    "Dividend pay-date must be aware and on/after ex-date."
                )
        normalized.append(
            DividendEvent(
                event.event_id,
                event.asset,
                ex_date,
                pay_date,
                event.amount_per_share,
                event.source,
            )
        )
    return tuple(sorted(normalized, key=lambda event: (event.ex_date, event.event_id)))


def dividend_frame_to_events(frame: pd.DataFrame) -> tuple[DividendEvent, ...]:
    """Convert an explicitly selected ex-date cash approximation to normal events."""
    return tuple(
        DividendEvent(
            f"{asset}:{session.isoformat()}",
            asset,
            session,
            None,
            float(amount),
            "bar_event_series",
        )
        for session, row in frame.iterrows()
        for asset, amount in row.items()
        if amount != 0
    )
