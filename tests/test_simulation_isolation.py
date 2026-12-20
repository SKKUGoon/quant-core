import pandas as pd
import pytest

from quant_core.accounting.fill import Fill
from quant_core.accounting.ledger import PortfolioLedger
from quant_core.simulation import (
    MarketPhase,
    MarketSession,
    OrderRequest,
    OrderSide,
    PortfolioSimulator,
    SimulationClock,
    Strategy,
    StrategyContext,
    StrategyDecision,
)
from quant_core.simulation.order_queue import OrderQueue

OPEN = pd.Timestamp("2025-01-06 14:30", tz="UTC")


def test_pending_order_index_survives_all_transitions() -> None:
    queue = OrderQueue()
    request = OrderRequest(
        "A", OrderSide.BUY, 2, OPEN, OPEN, MarketPhase.OPEN_EXECUTION, expires_at=OPEN
    )
    orders = queue.enqueue_orders("d", (request,) * 5)
    pending = queue.copy_for_settlement()
    pending.apply_execution_event("a", orders[0].order_id, quantity=1)
    pending.request_cancellation(orders[1].order_id)
    pending.apply_execution_event("b", orders[2].order_id, rejected=True)
    pending.apply_execution_event("c", orders[3].order_id, quantity=2)
    assert pending.expire_orders(OPEN) == ()
    adjusted = pending.adjust_open_orders_for_split("A", 2)
    assert [item.remaining_quantity for item in adjusted] == [2, 4]
    assert pending.claim_eligible_orders(OPEN, MarketPhase.OPEN_EXECUTION) == adjusted
    assert len(pending.expire_orders(OPEN + pd.Timedelta(seconds=1))) == 2
    assert pending.snapshot_open_orders() == ()
    assert len(pending.all_orders()) == 5
    assert queue.snapshot_open_orders() == orders


def test_discarded_settlement_leaves_committed_ledger_intact() -> None:
    ledger = PortfolioLedger(["A"])
    ledger.deposit_cash(25)
    buy = Fill(OPEN, "A", 1, 10, "test", "open")
    ledger.settle_fills([buy])
    pending = ledger._copy_for_settlement()
    pending.settle_fills([buy])
    with pytest.raises(ValueError):
        pending.settle_fills([buy])
    assert len(pending.lot_transactions) == 2
    assert len(ledger.lot_transactions) == 1
    assert ledger.strategy_cash == 15
    assert ledger.holdings["A"] == 1


class CheckHistory(Strategy):
    def fresh(self) -> "CheckHistory":
        return CheckHistory()

    def subscriptions(self) -> frozenset[MarketPhase]:
        return frozenset({MarketPhase.POST_CLOSE_DECISION})

    def decide(self, context: StrategyContext) -> StrategyDecision:
        expected = {
            6: ([100.0], [100.0]),
            7: ([50.0, 50.0], [50.0, 50.0]),
            8: ([25.0, 25.0, 25.0], [50.0, 50.0, 80.0]),
            9: ([25.0, 25.0, 25.0, 26.0], [50.0, 50.0, 80.0, 26.0]),
        }
        prices, signals = expected[context.event.time.day]
        assert context.known_closes["A"].tolist() == prices
        context.known_closes.iloc[0, 0] = 999.0
        assert context.known_signal_closes["A"].tolist() == signals
        context.known_signal_closes.iloc[0, 0] = 888.0
        return StrategyDecision()


def test_split_adjustment_and_signal_history_are_isolated() -> None:
    sessions = []
    for index, price in enumerate([100.0, 50.0, 25.0, 26.0]):
        opening = OPEN + pd.Timedelta(days=index)
        sessions.append(
            MarketSession(
                opening,
                opening + pd.Timedelta(hours=6),
                {"A": price},
                {"A": price},
                split_factors={"A": 2.0} if index in (1, 2) else None,
                signal_closes={"A": 80.0} if index == 2 else None,
            )
        )
    engine = PortfolioSimulator(
        SimulationClock(sessions), (CheckHistory(), CheckHistory()), 1000.0
    )
    pd.testing.assert_frame_equal(engine.run().balances, engine.run().balances)
