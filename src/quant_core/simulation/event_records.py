"""Committed decisions, order transitions, fills and account snapshots."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from quant_core.simulation.execution_model import ExecutionEvent
from quant_core.simulation.order_queue import QueuedOrder
from quant_core.simulation.strategy import (
    AccountSnapshot,
    CommittedFill,
    StrategyDecision,
)


@dataclass
class EventRecords:
    decisions: list[dict[str, object]] = field(default_factory=list)
    orders: list[dict[str, object]] = field(default_factory=list)
    executions: list[dict[str, object]] = field(default_factory=list)
    balances: list[dict[str, object]] = field(default_factory=list)
    tax: list[dict[str, object]] = field(default_factory=list)
    cash_flows: list[dict[str, object]] = field(default_factory=list)
    dividends: list[dict[str, object]] = field(default_factory=list)

    committed_fills: list[CommittedFill] = field(default_factory=list, init=False)

    def record_decision(
        self,
        decision_id: str,
        time: pd.Timestamp,
        strategy_name: str,
        decision: StrategyDecision,
    ) -> None:
        self.decisions.append(
            {
                "decision_id": decision_id,
                "time": time,
                "strategy": strategy_name,
                "reason": decision.reason,
                "metadata": dict(decision.metadata),
            }
        )

    def record_orders(
        self, time: pd.Timestamp, orders: tuple[QueuedOrder, ...]
    ) -> None:
        for order in orders:
            self.orders.append(
                {
                    "time": time,
                    "order_id": order.order_id,
                    "decision_id": order.decision_id,
                    "status": order.status.value,
                    "asset": order.request.asset,
                    "side": order.request.side.value,
                    "lot_id": order.request.lot_id,
                    "metadata": dict(order.request.metadata or {}),
                    "requested": order.request.quantity,
                    "filled": order.filled_quantity,
                }
            )

    def record_executions(
        self,
        time: pd.Timestamp,
        events: tuple[ExecutionEvent, ...],
        orders: tuple[QueuedOrder, ...],
    ) -> None:
        for event, order in zip(events, orders, strict=True):
            fill = event.fill
            metadata = (
                dict(order.request.metadata or {})
                if fill is None
                else dict(fill.metadata)
            )
            if fill is not None:
                self.committed_fills.append(
                    CommittedFill(
                        str(event.execution_id),
                        str(order.request.asset),
                        float(fill.quantity),
                        float(fill.price),
                        float(fill.fee),
                        metadata,
                    )
                )
            self.executions.append(
                {
                    "time": time,
                    "execution_id": event.execution_id,
                    "order_id": event.order_id,
                    "asset": order.request.asset,
                    "side": order.request.side.value,
                    "decision_id": order.decision_id,
                    "quantity": 0.0 if fill is None else fill.quantity,
                    "price": None if fill is None else fill.price,
                    "fee": 0.0 if fill is None else fill.fee,
                    "metadata": metadata,
                    "lot_id": order.request.lot_id if fill is None else fill.lot_id,
                    "rejection_reason": event.rejection_reason,
                }
            )

    def record_snapshot(
        self,
        time: pd.Timestamp,
        phase: str,
        snapshot: AccountSnapshot,
        *,
        tax_liability: float = 0.0,
    ) -> None:
        self.balances.append(
            {
                "time": time,
                "phase": phase,
                "cash": snapshot.cash,
                "holdings": dict(snapshot.holdings),
                "portfolio_value": snapshot.portfolio_value,
                "tax_liability": tax_liability,
                "after_tax_nav": snapshot.portfolio_value - tax_liability,
            }
        )
