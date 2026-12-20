"""Run-local order identities, validity, and lifecycle transitions."""

from __future__ import annotations

import math
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, replace
from enum import StrEnum

import pandas as pd

from quant_core.simulation.clock import MarketPhase


class OrderSide(StrEnum):
    BUY = "buy"
    SELL = "sell"


class OrderStatus(StrEnum):
    QUEUED = "queued"
    PARTIALLY_FILLED = "partially_filled"
    FILLED = "filled"
    REJECTED = "rejected"
    CANCELLED = "cancelled"
    EXPIRED = "expired"


@dataclass(frozen=True)
class OrderRequest:
    asset: str
    side: OrderSide
    quantity: float
    submitted_at: pd.Timestamp
    eligible_at: pd.Timestamp
    execution_phase: MarketPhase
    expires_at: pd.Timestamp | None = None
    limit_price: float | None = None
    stop_price: float | None = None
    lot_id: str | None = None
    metadata: Mapping[str, object] | None = None

    def __post_init__(self) -> None:
        submitted = pd.Timestamp(self.submitted_at)
        eligible = pd.Timestamp(self.eligible_at)
        expiry = None if self.expires_at is None else pd.Timestamp(self.expires_at)
        if not self.asset or not math.isfinite(self.quantity) or self.quantity <= 0:
            raise ValueError("Order requires an asset and positive finite quantity")
        if submitted.tzinfo is None or eligible.tzinfo is None or eligible < submitted:
            raise ValueError("Order timestamps must be aware and chronological")
        if expiry is not None and (expiry.tzinfo is None or expiry < eligible):
            raise ValueError("Order expiry must be aware and follow eligibility")
        if self.limit_price is not None and (
            not math.isfinite(self.limit_price) or self.limit_price <= 0
        ):
            raise ValueError("Limit price must be positive and finite")
        if self.stop_price is not None and (
            not math.isfinite(self.stop_price) or self.stop_price <= 0
        ):
            raise ValueError("Stop price must be positive and finite")
        if self.stop_price is not None and self.limit_price is not None:
            raise ValueError(
                "Combined stop-limit orders require a separate execution model"
            )
        if (
            self.stop_price is not None
            and self.execution_phase != MarketPhase.INTRADAY_EXECUTION
        ):
            raise ValueError("Stop orders execute in the intraday phase")
        object.__setattr__(self, "side", OrderSide(self.side))
        object.__setattr__(self, "execution_phase", MarketPhase(self.execution_phase))
        object.__setattr__(self, "submitted_at", submitted)
        object.__setattr__(self, "eligible_at", eligible)
        object.__setattr__(self, "expires_at", expiry)
        object.__setattr__(self, "metadata", dict(self.metadata or {}))


@dataclass(frozen=True)
class QueuedOrder:
    order_id: str
    decision_id: str
    request: OrderRequest
    filled_quantity: float = 0.0
    status: OrderStatus = OrderStatus.QUEUED

    @property
    def remaining_quantity(self) -> float:
        return max(0.0, self.request.quantity - self.filled_quantity)


class OrderQueue:
    def __init__(self) -> None:
        self._orders: dict[str, QueuedOrder] = {}
        self._open_ids: dict[str, None] = {}
        self._applied_execution_ids: set[str] = set()

    def copy_for_settlement(self) -> OrderQueue:
        # Settlement replaces frozen order records and only mutates these containers.
        pending = OrderQueue()
        pending._open_ids = self._open_ids.copy()
        pending._orders = self._orders.copy()
        pending._applied_execution_ids = self._applied_execution_ids.copy()
        return pending

    def enqueue_orders(
        self, decision_id: str, requests: tuple[OrderRequest, ...]
    ) -> tuple[QueuedOrder, ...]:
        if not decision_id:
            raise ValueError("Decision ID is required")
        if any(order.decision_id == decision_id for order in self._orders.values()):
            raise ValueError("Decision ID was already submitted")
        created = tuple(
            QueuedOrder(
                f"order-{len(self._orders) + position + 1}",
                decision_id,
                deepcopy(request),
            )
            for position, request in enumerate(requests)
        )
        for order in created:
            self._open_ids[order.order_id] = None
            self._orders[order.order_id] = order
        return created

    def claim_eligible_orders(
        self, time: pd.Timestamp, phase: MarketPhase
    ) -> tuple[QueuedOrder, ...]:
        return tuple(
            order
            for order in self._open_orders()
            if order.request.execution_phase == phase
            and order.request.eligible_at <= time
            and (order.request.expires_at is None or time <= order.request.expires_at)
        )

    def request_cancellation(self, order_id: str) -> QueuedOrder:
        order = self._orders[order_id]
        if order.status not in (OrderStatus.QUEUED, OrderStatus.PARTIALLY_FILLED):
            raise ValueError("Only open orders can be cancelled")
        updated = replace(order, status=OrderStatus.CANCELLED)
        self._orders[order_id] = updated
        del self._open_ids[order_id]
        return updated

    def apply_execution_event(
        self,
        execution_id: str,
        order_id: str,
        *,
        quantity: float = 0.0,
        rejected: bool = False,
    ) -> QueuedOrder:
        if execution_id in self._applied_execution_ids:
            raise ValueError("Execution event was already applied")
        order = self._orders[order_id]
        if order.status not in (OrderStatus.QUEUED, OrderStatus.PARTIALLY_FILLED):
            raise ValueError("Execution requires an open order")
        if rejected:
            if quantity != 0:
                raise ValueError("Rejected order cannot fill")
            updated = replace(order, status=OrderStatus.REJECTED)
        else:
            if (
                not math.isfinite(quantity)
                or quantity <= 0
                or quantity > order.remaining_quantity + 1e-9
            ):
                raise ValueError("Invalid execution quantity")
            filled = min(order.request.quantity, order.filled_quantity + quantity)
            updated = replace(
                order,
                filled_quantity=filled,
                status=OrderStatus.FILLED
                if filled >= order.request.quantity - 1e-9
                else OrderStatus.PARTIALLY_FILLED,
            )
        self._orders[order_id] = updated
        if updated.status != OrderStatus.PARTIALLY_FILLED:
            del self._open_ids[order_id]
        self._applied_execution_ids.add(execution_id)
        return updated

    def expire_orders(self, time: pd.Timestamp) -> tuple[QueuedOrder, ...]:
        expired = []
        for order in self._open_orders():
            if order.request.expires_at is not None and time > order.request.expires_at:
                updated = replace(order, status=OrderStatus.EXPIRED)
                self._orders[order.order_id] = updated
                del self._open_ids[order.order_id]
                expired.append(updated)
        return tuple(expired)

    def adjust_open_orders_for_split(
        self, asset: str, factor: float
    ) -> tuple[QueuedOrder, ...]:
        if not math.isfinite(factor) or factor <= 0:
            raise ValueError("Split factor must be positive")
        adjusted = []
        for order in self.snapshot_open_orders():
            if order.request.asset != asset:
                continue
            request = replace(
                order.request,
                quantity=order.request.quantity * factor,
                limit_price=None
                if order.request.limit_price is None
                else order.request.limit_price / factor,
                stop_price=None
                if order.request.stop_price is None
                else order.request.stop_price / factor,
            )
            updated = replace(
                order, request=request, filled_quantity=order.filled_quantity * factor
            )
            self._orders[order.order_id] = updated
            adjusted.append(updated)
        return tuple(adjusted)

    def _open_orders(self) -> tuple[QueuedOrder, ...]:
        # Snapshot keys in submission order before expiry changes the active set.
        return tuple(self._orders[key] for key in self._open_ids)

    def snapshot_open_orders(self) -> tuple[QueuedOrder, ...]:
        return deepcopy(self._open_orders())

    def all_orders(self) -> tuple[QueuedOrder, ...]:
        return tuple(self._orders.values())
