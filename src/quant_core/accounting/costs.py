"""Explicit current IBKR US ETF fee scenario; pure quotes and atomic commits."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from decimal import ROUND_CEILING, Decimal

import pandas as pd

D = Decimal


@dataclass(frozen=True)
class OrderCost:
    asset: str
    quantity: float
    reference_price: float
    fill_price: float
    fee: float
    slippage_cost: float
    components: dict[str, float]
    cap_applied: bool


@dataclass(frozen=True)
class BatchCostQuote:
    orders: tuple[OrderCost, ...]
    month: str
    initial_volume: Decimal
    final_volume: Decimal
    generation: int


class IbkrCostModel:
    """2026 public-rate scenario, ARCA closing-auction proxy, no rebates.

    Raw component decimals are summed and total explicit fee rounded up to cents.
    NYSE/FINRA pass-through are fractions of base commission, not trade value.
    Quote calls never advance the monthly counter; only committed fills do.
    """

    def __init__(
        self, plan: str = "fixed", slippage_bps: float = 0.0, tiered_cap: float = 0.01
    ) -> None:
        if (
            plan not in ("fixed", "tiered")
            or not math.isfinite(slippage_bps)
            or not 0 <= slippage_bps < 10000
            or tiered_cap not in (0.01, 0.005)
        ):
            raise ValueError("Invalid IBKR cost scenario")
        self.plan = plan
        self.slippage_bps = slippage_bps
        self.tiered_cap = tiered_cap
        self.month: str | None = None
        self.monthly_volume = D(0)
        self.generation = 0

    def fresh(self) -> IbkrCostModel:
        return IbkrCostModel(self.plan, self.slippage_bps, self.tiered_cap)

    def quote_batch(
        self, session: pd.Timestamp, orders: Iterable, prices: Mapping[str, float]
    ) -> BatchCostQuote:
        session = pd.Timestamp(session)
        if session.tzinfo is None:
            raise ValueError("Fee sessions require timezone")
        month = session.tz_convert("America/New_York").strftime("%Y-%m")
        initial = self.monthly_volume if month == self.month else D(0)
        volume = initial
        orders = list(orders)
        ordered = [order for order in orders if order.quantity < 0] + [
            order for order in orders if order.quantity >= 0
        ]
        quotes = []
        for order in ordered:
            quantity = D(str(abs(order.quantity)))
            reference = D(str(prices[order.asset]))
            if (
                not quantity.is_finite()
                or quantity != quantity.to_integral_value()
                or not reference.is_finite()
                or reference <= 0
            ):
                raise ValueError("Fees require positive prices and integer quantities")
            execution = reference * (
                D(1)
                + D(str(self.slippage_bps))
                / D(10000)
                * (1 if order.quantity > 0 else -1)
            )
            notional = quantity * execution
            raw = {
                key: D(0)
                for key in (
                    "commission",
                    "sec",
                    "finra",
                    "cat",
                    "clearing",
                    "exchange",
                    "nyse_pass_through",
                    "finra_pass_through",
                )
            }
            capped = False
            if quantity:
                if self.plan == "fixed":
                    uncapped = max(D(1), quantity * D(".005"))
                    cap = notional * D(".01")
                else:
                    remaining = quantity
                    cursor = volume
                    commission = D(0)
                    for boundary, rate in [
                        (D(300000), D(".0035")),
                        (D(3000000), D(".002")),
                        (D(20000000), D(".0015")),
                        (D(100000000), D(".001")),
                        (D("Infinity"), D(".0005")),
                    ]:
                        amount = min(remaining, max(D(0), boundary - cursor))
                        commission += amount * rate
                        remaining -= amount
                        cursor += amount
                        if not remaining:
                            break
                    uncapped = max(D(".35"), commission)
                    cap = notional * D(str(self.tiered_cap))
                capped = uncapped > cap
                raw["commission"] = min(uncapped, cap)
                if order.quantity < 0:
                    raw["sec"] = notional * D(".0000206")
                    raw["finra"] = min(D("9.79"), quantity * D(".000195"))
                raw["cat"] = quantity * D(".000003")
                if self.plan == "tiered":
                    raw["clearing"] = min(quantity * D(".00020"), notional * D(".005"))
                    raw["exchange"] = (
                        quantity * D(".0012")
                        if execution >= 1
                        else notional * D(".001")
                    )
                    raw["nyse_pass_through"] = raw["commission"] * D(".000175")
                    raw["finra_pass_through"] = min(
                        D("9.79"), raw["commission"] * D(".00056")
                    )
                    if not capped:
                        volume += quantity
            raw_total = sum(raw.values(), D(0))
            fee = raw_total.quantize(D(".01"), rounding=ROUND_CEILING)
            components = {key: float(value) for key, value in raw.items()}
            components["rounding"] = float(fee - raw_total)
            quotes.append(
                OrderCost(
                    order.asset,
                    float(order.quantity),
                    float(reference),
                    float(execution),
                    float(fee),
                    float(quantity * abs(execution - reference)),
                    components,
                    capped,
                )
            )
        return BatchCostQuote(tuple(quotes), month, initial, volume, self.generation)

    def commit_batch(self, quote: BatchCostQuote) -> None:
        if quote.generation != self.generation:
            raise ValueError("Stale or already committed fee quote")
        self.month, self.monthly_volume = quote.month, quote.final_volume
        self.generation += 1
