"""Translate point-in-time Feature states into ordinary simulator orders."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import replace
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict

from quant_core.accounting.lots import PositionLot
from quant_core.features.base import Feature, FeatureSignal
from quant_core.features.value import FeatureValue
from quant_core.simulation.clock import MarketPhase
from quant_core.simulation.order_queue import QueuedOrder
from quant_core.simulation.strategy import Strategy, StrategyContext, StrategyDecision


class FeatureDecisionView(BaseModel):
    """Pre-open information a policy can use to size orders and select lots."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)
    as_of: datetime
    close_at: datetime
    cash: float
    portfolio_value: float
    open_orders: tuple[QueuedOrder, ...]
    open_lots: tuple[PositionLot, ...]


type FeatureInputs = Mapping[str, tuple[Feature[Any, Any], Sequence[FeatureValue[Any]]]]
type OrderPolicy = Callable[
    [FeatureDecisionView, Mapping[str, FeatureSignal]], StrategyDecision
]


class FeatureOrderStrategy(Strategy):
    """Evaluate named Features once per session and apply a stateless order policy."""

    def __init__(self, features: FeatureInputs, order_policy: OrderPolicy) -> None:
        if not features or any(not name.strip() for name in features):
            raise ValueError("At least one named Feature is required")
        self._features = {
            name: (feature, tuple(history))
            for name, (feature, history) in features.items()
        }
        self._order_policy = order_policy

    def fresh(self) -> FeatureOrderStrategy:
        return FeatureOrderStrategy(
            {
                name: (deepcopy(feature), history)
                for name, (feature, history) in self._features.items()
            },
            deepcopy(self._order_policy),
        )

    def subscriptions(self) -> frozenset[MarketPhase]:
        return frozenset({MarketPhase.PRE_OPEN_DECISION})

    def decide(self, context: StrategyContext) -> StrategyDecision:
        if context.event.phase != MarketPhase.PRE_OPEN_DECISION:
            raise ValueError("Feature orders require a pre-open decision")
        as_of = context.event.time
        signals = {
            name: feature.signal(history, as_of)
            for name, (feature, history) in self._features.items()
        }
        trace = {
            name: signal.model_dump(mode="json") for name, signal in signals.items()
        }
        decision = self._order_policy(
            FeatureDecisionView(
                as_of=as_of,
                close_at=context.event.session.close_at,
                cash=context.account.cash,
                portfolio_value=context.account.portfolio_value,
                open_orders=context.open_orders,
                open_lots=context.account.open_lots,
            ),
            signals,
        )
        orders = tuple(
            replace(order, metadata={**(order.metadata or {}), "features": trace})
            for order in decision.orders
        )
        return replace(
            decision, orders=orders, metadata={**decision.metadata, "features": trace}
        )
