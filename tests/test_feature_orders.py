from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest

from quant_core.features.base import Feature
from quant_core.features.value import FeatureValue
from quant_core.simulation.clock import MarketPhase, MarketSession, SimulationClock
from quant_core.simulation.feature_strategy import (
    FeatureDecisionView,
    FeatureOrderStrategy,
    FeatureSignal,
)
from quant_core.simulation.order_queue import OrderRequest, OrderSide
from quant_core.simulation.portfolio_simulator import PortfolioSimulator
from quant_core.simulation.strategy import StrategyDecision

OPEN = datetime(2025, 1, 6, 15, tzinfo=UTC)
DAY = timedelta(days=1)


class LatestScore(Feature[int, int]):
    def calculate_state(self, history, as_of):
        latest = max(history, key=lambda value: value.reported_at)
        return FeatureValue[int](
            value=latest.value,
            reported_at=latest.reported_at,
            effective_at=latest.effective_at,
            evaluated_at=as_of,
        )

    def calc_feature_importance(self, value, as_of):
        return 1 / (1 + (as_of - value.reported_at).days)


def observation(
    score: int, reported_at: datetime, delay: timedelta = timedelta()
) -> FeatureValue[int]:
    return FeatureValue[int](
        value=score,
        effective_at=reported_at - 10 * DAY,
        reported_at=reported_at,
        evaluated_at=reported_at + delay,
    )


def test_release_boundary_and_future_evaluation_are_excluded():
    eligible = observation(1, OPEN - DAY)
    score = LatestScore().evaluate(
        [eligible, observation(9, OPEN), observation(8, OPEN - DAY / 2, DAY)], OPEN
    )
    assert score == FeatureValue[int](
        value=1,
        effective_at=eligible.effective_at,
        reported_at=eligible.reported_at,
        evaluated_at=OPEN,
    )


def signed_quantity_orders(
    view: FeatureDecisionView, signals: dict[str, FeatureSignal]
) -> StrategyDecision:
    assert not hasattr(view, "session")
    quantity = sum(
        signal.state.value * signal.importance for signal in signals.values()
    )
    lot_id = view.open_lots[-1].lot_id if quantity < 0 else None
    order = OrderRequest(
        "SPY",
        OrderSide.SELL if quantity < 0 else OrderSide.BUY,
        abs(quantity),
        pd.Timestamp(view.as_of),
        pd.Timestamp(view.as_of),
        MarketPhase.OPEN_EXECUTION,
        lot_id=lot_id,
    )
    return StrategyDecision(orders=(order,))


@pytest.mark.parametrize("use_second_feature", [False, True])
def test_feature_decisions_buy_two_lots_and_sell_only_two_shares_of_the_second(
    use_second_feature,
):
    scores = (10, 5, -2)
    histories = {
        "direction": (
            LatestScore(),
            [
                observation(
                    score - int(use_second_feature), OPEN + index * DAY - DAY / 2
                )
                for index, score in enumerate(scores)
            ],
        )
    }
    if use_second_feature:
        histories["offset"] = (
            LatestScore(),
            [observation(1, OPEN + index * DAY - DAY / 2) for index in range(3)],
        )
    sessions = [
        MarketSession(
            pd.Timestamp(OPEN + index * DAY),
            pd.Timestamp(OPEN + index * DAY + DAY / 4),
            {"SPY": 100.0},
            {"SPY": 104.0},
        )
        for index in range(3)
    ]
    simulator = PortfolioSimulator(
        SimulationClock(sessions),
        [FeatureOrderStrategy(histories, signed_quantity_orders)],
        5000,
    )
    result = simulator.run()
    assert list(result.executions.quantity) == [10, 5, -2]
    lots = result.open_lots.sort_values("acquired_at")
    assert list(lots.remaining_quantity) == [10, 3]
    assert result.executions.iloc[-1].lot_id == lots.iloc[-1].lot_id
    traces = [metadata["features"] for metadata in result.executions.metadata]
    assert set(traces[-1]) == set(histories)
    assert traces[0]["direction"]["state"]["value"] == 10 - int(use_second_feature)
    assert traces[-1]["direction"]["importance"] == 1
    assert result.decisions.iloc[-1].metadata["features"] == traces[-1]
    assert simulator.run().open_lots.equals(result.open_lots)


def test_open_orders_prevent_duplicate_orders_before_eligibility():
    def place_one_order(view, signals):
        if view.open_orders:
            return StrategyDecision(reason="awaiting previous order")
        return StrategyDecision(
            orders=(
                OrderRequest(
                    "SPY",
                    OrderSide.BUY,
                    1,
                    pd.Timestamp(view.as_of),
                    pd.Timestamp(OPEN + DAY),
                    MarketPhase.OPEN_EXECUTION,
                ),
            )
        )

    sessions = [
        MarketSession(
            pd.Timestamp(OPEN + day * DAY),
            pd.Timestamp(OPEN + day * DAY + DAY / 4),
            {"SPY": 10},
            {"SPY": 15},
        )
        for day in range(2)
    ]
    strategy = FeatureOrderStrategy(
        {"score": (LatestScore(), [observation(1, OPEN - DAY)])}, place_one_order
    )
    result = PortfolioSimulator(SimulationClock(sessions), [strategy], 100).run()
    assert list(result.executions.quantity) == [1]
    assert result.decisions.iloc[-1].reason == "awaiting previous order"
