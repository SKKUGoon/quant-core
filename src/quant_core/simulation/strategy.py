"""Order-producing strategy contract for every simulation run."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field

import pandas as pd

from quant_core.accounting.lots import PositionLot
from quant_core.simulation.clock import DecisionEvent, MarketPhase
from quant_core.simulation.order_queue import OrderRequest, QueuedOrder


@dataclass(frozen=True)
class AccountSnapshot:
    cash: float
    holdings: Mapping[str, float]
    portfolio_value: float
    open_lots: tuple[PositionLot, ...]


@dataclass(frozen=True)
class CommittedFill:
    execution_id: str
    asset: str
    quantity: float
    price: float
    fee: float
    metadata: Mapping[str, object]


@dataclass(frozen=True)
class StrategyContext:
    event: DecisionEvent
    account: AccountSnapshot
    known_closes: pd.DataFrame
    open_orders: tuple[QueuedOrder, ...]
    known_signal_closes: pd.DataFrame | None = None
    paid_dividends: float = 0.0
    paid_dividends_by_asset: Mapping[str, float] = field(default_factory=dict)
    committed_fills: tuple[CommittedFill, ...] = ()


@dataclass(frozen=True)
class StrategyDecision:
    orders: tuple[OrderRequest, ...] = ()
    cancel_order_ids: tuple[str, ...] = ()
    reason: str = ""
    metadata: Mapping[str, object] = field(default_factory=dict)


class Strategy(ABC):
    def required_execution_fee_rates(self) -> tuple[float, float] | None:
        """Declare fee assumptions that execution must match, if any."""
        return None

    @abstractmethod
    def subscriptions(self) -> frozenset[MarketPhase]:
        """Declare the market phases when the strategy can make a decision."""

    @abstractmethod
    def decide(self, context: StrategyContext) -> StrategyDecision:
        """Return orders using only the information in this context."""

    @abstractmethod
    def fresh(self) -> Strategy:
        """Return an independent strategy instance for a new simulation run."""
