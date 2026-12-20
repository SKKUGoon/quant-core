from __future__ import annotations

import pandas as pd
import pytest

from quant_core.simulation.backtest_result import BacktestResult
from quant_core.simulation.clock import MarketPhase, MarketSession, SimulationClock
from quant_core.simulation.execution_model import PriceExecutionModel
from quant_core.simulation.order_queue import OrderRequest, OrderSide
from quant_core.simulation.portfolio_simulator import PortfolioSimulator
from quant_core.simulation.strategy import Strategy, StrategyContext, StrategyDecision


class LotOrderScenario(Strategy):
    def __init__(
        self, second_day_orders: tuple[tuple[OrderSide, int, str | None], ...]
    ):
        self.second_day_orders = second_day_orders

    def fresh(self) -> LotOrderScenario:
        return LotOrderScenario(self.second_day_orders)

    def subscriptions(self) -> frozenset[MarketPhase]:
        return frozenset({MarketPhase.PRE_OPEN_DECISION})

    def decide(self, context: StrategyContext) -> StrategyDecision:
        day = context.event.time.day
        if day == 1:
            assert not context.committed_fills
        if day == 2:
            assert [fill.quantity for fill in context.committed_fills] == [4, 6]
            self.first_fills = context.committed_fills
        if day == 3:
            assert len(self.first_fills) == 2
            assert context.committed_fills[:2] == self.first_fills
            assert len({fill.execution_id for fill in context.committed_fills}) == len(
                context.committed_fills
            )
            assert all(fill.quantity != 0 for fill in context.committed_fills)
            return StrategyDecision()
        orders = (
            ((OrderSide.BUY, 4, None), (OrderSide.BUY, 6, None))
            if day == 1
            else self.second_day_orders
        )
        return StrategyDecision(
            tuple(
                OrderRequest(
                    "A",
                    side,
                    quantity,
                    context.event.time,
                    context.event.session.open_at,
                    MarketPhase.OPEN_EXECUTION,
                    lot_id=lot_id,
                    metadata={"signal": "example"},
                )
                for side, quantity, lot_id in orders
            )
        )


def simulate_lot_orders(*orders: tuple[OrderSide, int, str | None]) -> BacktestResult:
    sessions = []
    for day in range(1, 4):
        opening = pd.Timestamp(f"2024-07-0{day} 14:00", tz="UTC")
        prices = {"A": 10.0}
        sessions.append(
            MarketSession(opening, opening + pd.Timedelta(hours=6), prices, prices)
        )
    return PortfolioSimulator(
        SimulationClock(sessions),
        (LotOrderScenario(orders),),
        101.0,
        execution_model=PriceExecutionModel(buy_fee_rate=0.01, sell_fee_rate=0.02),
    ).run()


def test_rejected_targeted_sale_preserves_shares_for_next_lot_sale() -> None:
    result = simulate_lot_orders(
        (OrderSide.SELL, 7, "lot-1"), (OrderSide.SELL, 6, "lot-2")
    )
    rejected, filled = result.executions.iloc[-2:].to_dict("records")
    assert rejected["rejection_reason"] == "Lot-directed sale exceeds selected lot"
    assert (rejected["asset"], rejected["lot_id"], rejected["metadata"]) == (
        "A",
        "lot-1",
        {"signal": "example"},
    )
    assert (filled["lot_id"], filled["quantity"]) == ("lot-2", -6)
    assert result.open_lots.lot_id.tolist() == ["lot-1"]
    assert result.balances.iloc[-1].cash == pytest.approx(58.8)


def test_rejected_lot_sale_cannot_fund_purchase() -> None:
    result = simulate_lot_orders(
        (OrderSide.SELL, 3, "missing-lot"), (OrderSide.BUY, 1, None)
    )
    assert result.executions.rejection_reason.tolist()[-2:] == [
        "Lot-directed sale exceeds selected lot",
        "insufficient_cash",
    ]
    assert result.balances.iloc[-1].cash == pytest.approx(0.0)
    assert result.open_lots.remaining_quantity.tolist() == [4, 6]
    assert len(result.lot_transactions) == 2


def test_fifo_sale_across_lots_allocates_both_fees_and_preserves_remaining_basis() -> (
    None
):
    result = simulate_lot_orders((OrderSide.SELL, 7, None))
    sales = result.lot_transactions.loc[result.lot_transactions.quantity < 0]
    assert sales.lot_id.tolist() == ["lot-1", "lot-2"]
    assert sales.quantity.tolist() == [-4, -3]
    assert sales.acquisition_fee.tolist() == pytest.approx([0.4, 0.3])
    assert sales.sale_fee.tolist() == pytest.approx([0.8, 0.6])
    assert result.open_lots.remaining_acquisition_fee.tolist() == pytest.approx([0.3])
    assert result.balances.iloc[-1].cash == pytest.approx(68.6)
