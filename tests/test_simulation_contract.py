from __future__ import annotations

import pandas as pd
import pytest

from quant_core.accounting import DividendEvent, japan_npr_policy
from quant_core.performance import daily_account_performance
from quant_core.simulation import (
    MarketPhase,
    MarketSession,
    OrderRequest,
    OrderSide,
    PortfolioSimulator,
    SessionSchedule,
    SimulationClock,
    Strategy,
    StrategyContext,
    StrategyDecision,
)


class ScheduledOrders(Strategy):
    def fresh(self) -> ScheduledOrders:
        return ScheduledOrders()

    def subscriptions(self) -> frozenset[MarketPhase]:
        return frozenset(
            {MarketPhase.PRE_OPEN_DECISION, MarketPhase.POST_CLOSE_DECISION}
        )

    def decide(self, context: StrategyContext) -> StrategyDecision:
        event = context.event
        assert isinstance(event.session, SessionSchedule)
        assert not hasattr(event.session, "open_prices")
        assert not hasattr(event.session, "close_prices")
        if event.phase == MarketPhase.POST_CLOSE_DECISION:
            assert context.known_closes.index[-1] == event.session.close_at
            return StrategyDecision()

        assert all(time < event.time for time in context.known_closes.index)
        assert all(time < event.time for time in context.known_signal_closes.index)
        if event.time.day not in (30, 31):
            return StrategyDecision()
        order = OrderRequest(
            asset="A",
            side=OrderSide.BUY if event.time.day == 30 else OrderSide.SELL,
            quantity=4,
            submitted_at=event.time,
            eligible_at=event.session.open_at,
            execution_phase=MarketPhase.OPEN_EXECUTION,
        )
        return StrategyDecision(orders=(order,))


def test_pre_open_order_is_independent_of_session_prices() -> None:
    opening = pd.Timestamp("2024-12-30 09:30", tz="America/New_York")
    results = []
    for price in (10.0, 15.0):
        session = MarketSession(
            opening,
            opening + pd.Timedelta(hours=6.5),
            {"A": price},
            {"A": price + 1},
            {"A": price + 2},
            {"A": price - 1},
        )
        results.append(
            PortfolioSimulator(
                SimulationClock([session]), [ScheduledOrders()], 1000
            ).run()
        )
    pd.testing.assert_frame_equal(
        results[0].orders, results[1].orders, check_exact=True
    )
    assert [result.executions.price.iloc[0] for result in results] == [10, 15]


def test_split_dividend_funding_and_tax_match_original_ledger() -> None:
    sessions = []
    for day, price in [
        ("2024-12-30", 10.0),
        ("2024-12-31", 7.0),
        ("2025-01-02", 8.0),
        ("2025-01-03", 9.0),
    ]:
        opening = pd.Timestamp(day + " 09:30", tz="America/New_York")
        split_day = day == "2024-12-31"
        dividends = (
            (DividendEvent("d", "A", opening, opening + pd.Timedelta(days=2), 0.5),)
            if split_day
            else ()
        )
        sessions.append(
            MarketSession(
                opening,
                opening + pd.Timedelta(hours=6.5),
                {"A": price},
                {"A": price},
                split_factors={"A": 2.0} if split_day else {},
                dividend_events=dividends,
                external_cash_flow=50.0 if day == "2025-01-02" else 0.0,
            )
        )
    clock = SimulationClock(sessions)
    gross = PortfolioSimulator(clock, [ScheduledOrders()], 1000.0).run()
    simulator = PortfolioSimulator(
        clock, [ScheduledOrders()], 1000.0, tax_policy=japan_npr_policy(2024, 2025)
    )
    net = simulator.run()
    assert gross.after_tax_nav == 1078.0
    assert net.after_tax_nav == 1076.4
    assert net.tax_payments.amount.tolist() == [1.6]
    assert net.total_return == pytest.approx(0.026025608386372134)
    assert daily_account_performance(net).flow.sum() == 50.0
    pd.testing.assert_frame_equal(
        net.balances, simulator.run().balances, check_exact=True
    )
