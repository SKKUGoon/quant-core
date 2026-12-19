"""Immutable acquisition records and pure, strict FIFO sale selection."""

from __future__ import annotations

import math
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field, fields
from typing import Protocol

import pandas as pd


@dataclass(frozen=True)
class PositionLot:
    lot_id: str
    portfolio_lot_id: str
    asset: str
    acquired_at: pd.Timestamp
    acquisition_sequence: int
    acquisition_price: float
    remaining_quantity: float
    remaining_acquisition_fee: float = 0.0
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __deepcopy__(self, memo: dict[int, object]) -> PositionLot:
        """Share immutable acquisition values while isolating mutable metadata."""
        cloned = object.__new__(type(self))
        memo[id(self)] = cloned
        immutable_fields = {
            "lot_id",
            "portfolio_lot_id",
            "asset",
            "acquired_at",
            "acquisition_sequence",
            "acquisition_price",
            "remaining_quantity",
            "remaining_acquisition_fee",
        }
        for definition in fields(self):
            value = getattr(self, definition.name)
            object.__setattr__(
                cloned,
                definition.name,
                value if definition.name in immutable_fields else deepcopy(value, memo),
            )
        return cloned


@dataclass(frozen=True)
class PortfolioLot:
    lot_id: str
    positions: tuple[PositionLot, ...]


@dataclass(frozen=True)
class SaleContext:
    session: pd.Timestamp
    execution_price: float


class LotSellability(Protocol):
    def __call__(self, lot: PositionLot, sale: SaleContext) -> bool: ...


@dataclass(frozen=True)
class CalendarDaySaleRestriction:
    restricted_calendar_days: int = 30
    calendar_timezone: str = "America/New_York"
    allow_loss_sales: bool = True

    def __post_init__(self) -> None:
        if (
            isinstance(self.restricted_calendar_days, bool)
            or not isinstance(self.restricted_calendar_days, int)
            or self.restricted_calendar_days < 0
        ):
            raise ValueError("Restricted calendar days must be a nonnegative integer")
        pd.Timestamp("2000-01-01", tz=self.calendar_timezone)

    def __call__(self, lot: PositionLot, sale: SaleContext) -> bool:
        acquired = pd.Timestamp(lot.acquired_at)
        session = pd.Timestamp(sale.session)
        if acquired.tzinfo is None or session.tzinfo is None or session < acquired:
            raise ValueError("Lot and sale times must be aware and chronological")
        if not math.isfinite(sale.execution_price) or sale.execution_price <= 0:
            raise ValueError("Sale price must be positive and finite")
        age = (
            session.tz_convert(self.calendar_timezone).date()
            - acquired.tz_convert(self.calendar_timezone).date()
        ).days
        return age > self.restricted_calendar_days or (
            self.allow_loss_sales and sale.execution_price < lot.acquisition_price
        )


@dataclass(frozen=True)
class LotSaleAllocation:
    lot_id: str
    quantity: float


@dataclass(frozen=True)
class FifoSalePlan:
    asset: str
    requested_quantity: float
    allocations: tuple[LotSaleAllocation, ...]
    blocked_lot_id: str | None = None

    @property
    def executable_quantity(self) -> float:
        return sum(allocation.quantity for allocation in self.allocations)

    @property
    def unfilled_quantity(self) -> float:
        return max(0.0, self.requested_quantity - self.executable_quantity)


def select_fifo_lots_for_sale(
    lots: tuple[PositionLot, ...],
    asset: str,
    requested_quantity: float,
    sale: SaleContext,
    is_lot_sellable: LotSellability | None = None,
) -> FifoSalePlan:
    if not math.isfinite(requested_quantity) or requested_quantity < 0:
        raise ValueError("Sale quantity must be finite and nonnegative")
    selected = sorted(
        (lot for lot in lots if lot.asset == asset),
        key=lambda lot: (lot.acquired_at, lot.acquisition_sequence),
    )
    if requested_quantity > sum(lot.remaining_quantity for lot in selected) + 1e-9:
        raise ValueError("Sale quantity exceeds holdings")
    remaining = requested_quantity
    allocations = []
    blocked = None
    for lot in selected:
        if remaining <= 1e-10:
            break
        if pd.Timestamp(sale.session) < lot.acquired_at:
            raise ValueError("Cannot sell before acquisition")
        if is_lot_sellable is not None and not is_lot_sellable(lot, sale):
            blocked = lot.lot_id
            break
        quantity = min(lot.remaining_quantity, remaining)
        allocations.append(LotSaleAllocation(lot.lot_id, quantity))
        remaining -= quantity
    return FifoSalePlan(asset, requested_quantity, tuple(allocations), blocked)
