"""Deterministic, timezone-aware market phases for simulation."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType

import pandas as pd

from quant_core.accounting.corporate_actions import DividendEvent


class MarketPhase(StrEnum):
    PRE_OPEN_DECISION = "pre_open_decision"
    OPEN_EXECUTION = "open_execution"
    INTRADAY_EXECUTION = "intraday_execution"
    CLOSE_EXECUTION = "close_execution"
    POST_CLOSE_DECISION = "post_close_decision"
    POST_CLOSE_EXECUTION = "post_close_execution"


@dataclass(frozen=True)
class MarketSession:
    open_at: pd.Timestamp
    close_at: pd.Timestamp
    open_prices: Mapping[str, float]
    close_prices: Mapping[str, float]
    high_prices: Mapping[str, float] | None = None
    low_prices: Mapping[str, float] | None = None
    currency: str = "USD"
    split_factors: Mapping[str, float] | None = None
    dividend_events: tuple[DividendEvent, ...] = ()
    external_cash_flow: float = 0.0
    signal_closes: Mapping[str, float] | None = None

    def __post_init__(self) -> None:
        opening = pd.Timestamp(self.open_at)
        closing = pd.Timestamp(self.close_at)
        if opening.tzinfo is None or closing.tzinfo is None or closing <= opening:
            raise ValueError(
                "Market session requires aware, increasing open/close times"
            )
        if set(self.open_prices) != set(self.close_prices) or not self.open_prices:
            raise ValueError("Open and close prices must cover identical assets")
        if (self.high_prices is None) != (self.low_prices is None):
            raise ValueError("High and low prices must be supplied together")
        if self.high_prices is not None:
            if set(self.high_prices) != set(self.close_prices) or set(
                self.low_prices
            ) != set(self.close_prices):
                raise ValueError("OHLC prices must cover identical assets")
            for asset in self.close_prices:
                if not (
                    math.isfinite(self.low_prices[asset])
                    and math.isfinite(self.high_prices[asset])
                    and 0
                    < self.low_prices[asset]
                    <= min(self.open_prices[asset], self.close_prices[asset])
                    <= max(self.open_prices[asset], self.close_prices[asset])
                    <= self.high_prices[asset]
                ):
                    raise ValueError("OHLC prices are inconsistent")
        if not self.currency:
            raise ValueError("Market currency is required")
        if not math.isfinite(self.external_cash_flow) or self.external_cash_flow < 0:
            raise ValueError("External cash flow must be finite and nonnegative")
        if self.split_factors is not None and (
            set(self.split_factors).difference(self.close_prices)
            or any(
                not math.isfinite(value) or value <= 0
                for value in self.split_factors.values()
            )
        ):
            raise ValueError("Split factors require known assets and positive factors")
        if any(
            dividend.asset not in self.close_prices
            or dividend.pay_date is None
            or pd.Timestamp(dividend.ex_date).tzinfo is None
            or pd.Timestamp(dividend.pay_date).tzinfo is None
            or pd.Timestamp(dividend.pay_date) < pd.Timestamp(dividend.ex_date)
            or pd.Timestamp(dividend.ex_date).tz_convert(opening.tz).date()
            != opening.date()
            for dividend in self.dividend_events
        ):
            raise ValueError(
                "Dividend events need matching ex-session and aware pay dates"
            )
        if any(
            not math.isfinite(float(price)) or price <= 0
            for prices in (self.open_prices, self.close_prices)
            for price in prices.values()
        ):
            raise ValueError("Market prices must be positive and finite")
        if self.signal_closes is not None and (
            set(self.signal_closes) != set(self.close_prices)
            or any(
                not math.isfinite(float(price)) or price <= 0
                for price in self.signal_closes.values()
            )
        ):
            raise ValueError(
                "Signal closes must cover market assets with positive finite values"
            )
        object.__setattr__(self, "open_at", opening)
        object.__setattr__(self, "close_at", closing)
        object.__setattr__(
            self, "open_prices", MappingProxyType(dict(self.open_prices))
        )
        object.__setattr__(
            self, "close_prices", MappingProxyType(dict(self.close_prices))
        )
        if self.high_prices is not None:
            object.__setattr__(
                self, "high_prices", MappingProxyType(dict(self.high_prices))
            )
            object.__setattr__(
                self, "low_prices", MappingProxyType(dict(self.low_prices))
            )
        object.__setattr__(
            self, "split_factors", MappingProxyType(dict(self.split_factors or {}))
        )
        if self.signal_closes is not None:
            object.__setattr__(
                self, "signal_closes", MappingProxyType(dict(self.signal_closes))
            )


@dataclass(frozen=True)
class MarketEvent:
    sequence: int
    time: pd.Timestamp
    phase: MarketPhase
    session: MarketSession


@dataclass(frozen=True, slots=True)
class SessionSchedule:
    open_at: pd.Timestamp
    close_at: pd.Timestamp
    currency: str


@dataclass(frozen=True, slots=True)
class DecisionEvent:
    """Expose session timing to strategies without carrying unobserved prices."""

    sequence: int
    time: pd.Timestamp
    phase: MarketPhase
    session: SessionSchedule

    @classmethod
    def from_market_event(cls, event: MarketEvent) -> DecisionEvent:
        session = event.session
        return cls(
            sequence=event.sequence,
            time=event.time,
            phase=event.phase,
            session=SessionSchedule(
                session.open_at, session.close_at, session.currency
            ),
        )


class SimulationClock:
    def __init__(
        self,
        sessions: Iterable[MarketSession],
        *,
        include_post_close_execution: bool = False,
    ) -> None:
        self.sessions = tuple(sessions)
        self.include_post_close_execution = include_post_close_execution
        if not self.sessions:
            raise ValueError("At least one market session is required")
        for previous, current in zip(self.sessions, self.sessions[1:]):
            if previous.close_at >= current.open_at:
                raise ValueError("Market sessions must be chronological and disjoint")
            if set(previous.close_prices) != set(current.close_prices):
                raise ValueError("Market assets must remain consistent")
            if previous.currency != current.currency:
                raise ValueError("Market currency must remain consistent")

    def events(self) -> tuple[MarketEvent, ...]:
        phases = (
            MarketPhase.PRE_OPEN_DECISION,
            MarketPhase.OPEN_EXECUTION,
            MarketPhase.INTRADAY_EXECUTION,
            MarketPhase.CLOSE_EXECUTION,
            MarketPhase.POST_CLOSE_DECISION,
        )
        if self.include_post_close_execution:
            phases += (MarketPhase.POST_CLOSE_EXECUTION,)
        return tuple(
            MarketEvent(
                position * len(phases) + offset,
                session.open_at
                if offset < 2
                else (
                    session.open_at + pd.Timedelta(nanoseconds=1)
                    if phase == MarketPhase.INTRADAY_EXECUTION
                    else session.close_at
                ),
                phase,
                session,
            )
            for position, session in enumerate(self.sessions)
            for offset, phase in enumerate(phases)
        )
