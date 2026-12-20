"""Single owner of portfolio balances and cash-distribution entitlements."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import pandas as pd

from quant_core.accounting.corporate_actions import DividendEvent
from quant_core.accounting.lots import (
    FifoSalePlan,
    LotSaleAllocation,
    LotSellability,
    PortfolioLot,
    PositionLot,
    SaleContext,
    select_fifo_lots_for_sale,
)

if TYPE_CHECKING:
    from quant_core.accounting.fill import Fill


@dataclass(frozen=True)
class DividendReceivable:
    event: DividendEvent
    amount: float


class PortfolioLedger:
    def __init__(
        self, assets: Iterable[str], is_lot_sellable: LotSellability | None = None
    ) -> None:
        names = list(assets)
        if not names or len(set(names)) != len(names):
            raise ValueError("Ledger assets must be non-empty and unique.")
        self._holdings = pd.Series(0.0, index=names)
        self._lots: tuple[PositionLot, ...] = ()
        self._lot_sequence = 0
        self._batch_sequence = 0
        self.is_lot_sellable = is_lot_sellable
        self.lot_transactions: list[dict[str, object]] = []
        self._strategy_cash = 0.0
        self._reserve_cash = 0.0
        self._receivables: dict[str, DividendReceivable] = {}
        self._accrued_ids: set[str] = set()
        self._split_sessions: set[pd.Timestamp] = set()
        self.dividend_payments: list[dict[str, object]] = []

    def _copy_for_settlement(self) -> PortfolioLedger:
        # Settlement only appends to these journals. Isolate the lists and all
        # mutable balances, but avoid recursively copying finalized rows.
        return deepcopy(
            self,
            {
                id(self.lot_transactions): self.lot_transactions.copy(),
                id(self.dividend_payments): self.dividend_payments.copy(),
            },
        )

    @property
    def holdings(self) -> pd.Series:
        return self._holdings.copy()

    def get_open_lots(self, asset: str | None = None) -> tuple[PositionLot, ...]:
        return tuple(lot for lot in self._lots if asset is None or lot.asset == asset)

    def get_portfolio_lots(self) -> tuple[PortfolioLot, ...]:
        groups: dict[str, list[PositionLot]] = {}
        for lot in self._lots:
            groups.setdefault(lot.portfolio_lot_id, []).append(lot)
        return tuple(PortfolioLot(name, tuple(lots)) for name, lots in groups.items())

    def plan_fifo_sale(
        self, asset: str, quantity: float, sale: SaleContext
    ) -> FifoSalePlan:
        return select_fifo_lots_for_sale(
            self._lots, asset, quantity, sale, self.is_lot_sellable
        )

    @property
    def strategy_cash(self) -> float:
        return self._strategy_cash

    @property
    def reserve_cash(self) -> float:
        return self._reserve_cash

    @property
    def receivables(self) -> float:
        return sum(item.amount for item in self._receivables.values())

    @staticmethod
    def _validate_amount(amount: float) -> None:
        if not math.isfinite(amount) or amount < 0:
            raise ValueError("Cash amount must be finite and non-negative.")

    def deposit_cash(self, amount: float, *, to_reserve: bool = False) -> None:
        self._validate_amount(amount)
        if to_reserve:
            self._reserve_cash += amount
        else:
            self._strategy_cash += amount

    def deploy_reserve(self, amount: float) -> None:
        self._validate_amount(amount)
        if amount > self._reserve_cash + 1e-9:
            raise ValueError("Deployment exceeds available reserve cash.")
        self._reserve_cash = max(0.0, self._reserve_cash - amount)
        self._strategy_cash += amount

    def pay_tax(self, amount: float) -> None:
        """Pay an already assessed tax liability from strategy cash."""
        self._validate_amount(amount)
        if amount > self._strategy_cash + 1e-9:
            raise ValueError("Tax payment exceeds available strategy cash")
        self._strategy_cash = max(0.0, self._strategy_cash - amount)

    def mark_lot_high_water(self, prices: Mapping[str, float]) -> None:
        """Update the recorded peak price used by lot-aware strategies."""
        self._lots = tuple(
            replace(
                lot,
                metadata={
                    **lot.metadata,
                    "max_price_since_entry": max(
                        float(
                            lot.metadata.get(
                                "max_price_since_entry", lot.acquisition_price
                            )
                        ),
                        float(prices[lot.asset]),
                    ),
                },
            )
            for lot in self._lots
        )

    def allocation_budget(self, prices: Mapping[str, float]) -> float:
        return (
            float(self._holdings.dot(pd.Series(prices).reindex(self._holdings.index)))
            + self._strategy_cash
        )

    def strategy_value(self, prices: Mapping[str, float]) -> float:
        return self.allocation_budget(prices) + self.receivables

    def total_value(self, prices: Mapping[str, float]) -> float:
        return self.strategy_value(prices) + self._reserve_cash

    def apply_splits(self, session: pd.Timestamp, factors: pd.Series) -> None:
        if session in self._split_sessions:
            raise ValueError("Splits already processed for this session.")
        factors = factors.reindex(self._holdings.index)
        if any(not math.isfinite(value) or value < 0 for value in factors):
            raise ValueError("Split factors must be finite and non-negative.")
        changed_factors = factors[(factors != 0.0) & (factors != 1.0)].to_dict()
        if not changed_factors:
            self._split_sessions.add(session)
            return
        self._lots = tuple(
            replace(
                lot,
                remaining_quantity=lot.remaining_quantity * changed_factors[lot.asset],
                acquisition_price=lot.acquisition_price / changed_factors[lot.asset],
                metadata={
                    **lot.metadata,
                    **(
                        {
                            "max_price_since_entry": float(
                                lot.metadata["max_price_since_entry"]
                            )
                            / changed_factors[lot.asset]
                        }
                        if "max_price_since_entry" in lot.metadata
                        else {}
                    ),
                },
            )
            if lot.asset in changed_factors
            else lot
            for lot in self._lots
        )
        self._holdings *= factors.where(factors > 0, 1.0)
        self._split_sessions.add(session)

    def accrue_dividend(self, event: DividendEvent) -> float:
        if event.event_id in self._accrued_ids:
            raise ValueError("Dividend already accrued.")
        if event.asset not in self._holdings or event.pay_date is None:
            raise ValueError("Dividend must be normalized before accrual.")
        self._validate_amount(event.amount_per_share)
        amount = float(self._holdings[event.asset]) * event.amount_per_share
        self._receivables[event.event_id] = DividendReceivable(event, amount)
        self._accrued_ids.add(event.event_id)
        return amount

    def pay_due_dividends(self, through: pd.Timestamp) -> pd.Series:
        """Settle due receivables; retain actual pay-date even between trading sessions."""
        paid = pd.Series(0.0, index=self._holdings.index)
        for event_id, item in list(self._receivables.items()):
            if item.event.pay_date <= through:
                self._strategy_cash += item.amount
                paid[item.event.asset] += item.amount
                self.dividend_payments.append(
                    {
                        "event_id": event_id,
                        "asset": item.event.asset,
                        "pay_date": item.event.pay_date,
                        "amount": item.amount,
                    }
                )
                del self._receivables[event_id]
        return paid

    def settle_fills(
        self, fills: Iterable[Fill], *, portfolio_lot_id: str | None = None
    ) -> None:
        """Validate the whole batch before changing any balances; sales fund buys."""
        fills = list(fills)
        holdings = self._holdings.copy()
        cash = self._strategy_cash
        lots = list(self._lots)
        sequence = self._lot_sequence
        rows = []
        group_id = portfolio_lot_id or f"purchase-{self._batch_sequence + 1}"
        for fill in fills:
            if (
                fill.asset not in holdings
                or not math.isfinite(fill.quantity)
                or not math.isfinite(fill.price)
                or not math.isfinite(fill.fee)
                or fill.fee < 0
                or fill.price <= 0
            ):
                raise ValueError("Invalid fill.")
            if pd.isna(fill.session) or pd.Timestamp(fill.session).tzinfo is None:
                raise ValueError("Fill session must be timezone-aware")
            if fill.quantity > 0:
                sequence += 1
                lot = PositionLot(
                    f"lot-{sequence}",
                    group_id,
                    fill.asset,
                    pd.Timestamp(fill.session),
                    sequence,
                    float(fill.price),
                    float(fill.quantity),
                    fill.fee,
                    dict(fill.metadata),
                )
                lots.append(lot)
                rows.append(
                    {
                        "session": fill.session,
                        "lot_id": lot.lot_id,
                        "portfolio_lot_id": group_id,
                        "asset": fill.asset,
                        "quantity": fill.quantity,
                        "price": fill.price,
                        "acquisition_cost": fill.trade_value,
                        "acquisition_fee": fill.fee,
                        "sale_fee": 0.0,
                        "reason": fill.reason,
                    }
                )
            elif fill.quantity < 0:
                predicate = (
                    None if fill.phase == "corporate_action" else self.is_lot_sellable
                )
                if fill.lot_id is None:
                    plan = select_fifo_lots_for_sale(
                        tuple(lots),
                        fill.asset,
                        -fill.quantity,
                        SaleContext(fill.session, fill.price),
                        predicate,
                    )
                else:
                    selected = next(
                        (
                            lot
                            for lot in lots
                            if lot.lot_id == fill.lot_id and lot.asset == fill.asset
                        ),
                        None,
                    )
                    if (
                        selected is None
                        or selected.remaining_quantity + 1e-9 < -fill.quantity
                    ):
                        raise ValueError("Lot-directed sale exceeds selected lot")
                    if predicate is not None and not predicate(
                        selected, SaleContext(fill.session, fill.price)
                    ):
                        raise ValueError("Selected lot is restricted")
                    plan = FifoSalePlan(
                        fill.asset,
                        -fill.quantity,
                        (LotSaleAllocation(fill.lot_id, -fill.quantity),),
                    )
                if plan.unfilled_quantity > 1e-9:
                    raise ValueError("Fill violates FIFO sale restriction")
                lot_indices = {lot.lot_id: index for index, lot in enumerate(lots)}
                for allocation in plan.allocations:
                    index = lot_indices[allocation.lot_id]
                    lot = lots[index]
                    fee = (
                        lot.remaining_acquisition_fee
                        * allocation.quantity
                        / lot.remaining_quantity
                    )
                    lots[index] = replace(
                        lot,
                        remaining_quantity=max(
                            0.0, lot.remaining_quantity - allocation.quantity
                        ),
                        remaining_acquisition_fee=max(
                            0.0, lot.remaining_acquisition_fee - fee
                        ),
                    )
                    rows.append(
                        {
                            "session": fill.session,
                            "lot_id": lot.lot_id,
                            "portfolio_lot_id": lot.portfolio_lot_id,
                            "asset": fill.asset,
                            "quantity": -allocation.quantity,
                            "price": fill.price,
                            "acquisition_cost": allocation.quantity
                            * lot.acquisition_price,
                            "acquisition_fee": fee,
                            "sale_fee": fill.fee
                            * allocation.quantity
                            / (-fill.quantity),
                            "reason": fill.reason,
                        }
                    )
                lots = [lot for lot in lots if lot.remaining_quantity > 1e-12]
            holdings[fill.asset] += fill.quantity
            cash -= fill.trade_value + fill.fee
        tolerance = 1e-9 * max(
            1.0, abs(self._strategy_cash), sum(abs(fill.trade_value) for fill in fills)
        )
        if (holdings < -1e-10).any() or cash < -tolerance:
            raise ValueError("Orders exceed available holdings or cash.")
        self._lots = tuple(lots)
        self._lot_sequence = sequence
        self._batch_sequence += 1
        self.lot_transactions.extend(rows)
        self._holdings = holdings.clip(lower=0.0)
        self._strategy_cash = max(0.0, cash)
