"""Run one synthetic workload in a fresh Python process for comparable peak memory."""

import argparse
import hashlib
import json
import resource
import sys
from time import perf_counter

import pandas as pd

from quant_core.simulation import (
    MarketPhase,
    MarketSession,
    OrderRequest,
    OrderSide,
    PortfolioSimulator,
    PriceExecutionModel,
    SimulationClock,
    Strategy,
    StrategyContext,
    StrategyDecision,
)


class AlternatingOrders(Strategy):
    def __init__(self, orders: int):
        self.orders = orders

    def fresh(self) -> "AlternatingOrders":
        return AlternatingOrders(self.orders)

    def subscriptions(self) -> frozenset[MarketPhase]:
        return frozenset({MarketPhase.PRE_OPEN_DECISION})

    def decide(self, context: StrategyContext) -> StrategyDecision:
        side = OrderSide.SELL if context.account.holdings.get("A", 0) else OrderSide.BUY
        if len(context.committed_fills) != self.orders * len(context.known_closes):
            raise ValueError("Unexpected fill history")
        return StrategyDecision(
            tuple(
                OrderRequest(
                    "A",
                    side,
                    1,
                    context.event.time,
                    context.event.session.open_at,
                    MarketPhase.OPEN_EXECUTION,
                    metadata={"signal": "example"},
                )
                for _ in range(self.orders)
            )
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--orders", type=int, default=5)
    parser.add_argument("--sessions", type=int, default=500)
    args = parser.parse_args()
    opens = pd.bdate_range(
        "2022-01-03", periods=args.sessions, tz="UTC"
    ) + pd.Timedelta(hours=14)
    sessions = [
        MarketSession(t, t + pd.Timedelta(hours=6), {"A": 10.0}, {"A": 10.0})
        for t in opens
    ]
    engine = PortfolioSimulator(
        SimulationClock(sessions),
        (AlternatingOrders(args.orders),),
        1000.0,
        execution_model=PriceExecutionModel(buy_fee_rate=0.001, sell_fee_rate=0.001),
    )
    start = perf_counter()
    result = engine.run()
    elapsed = perf_counter() - start
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        1024**2 if sys.platform == "darwin" else 1024
    )
    outputs = {
        name: value.to_csv() if isinstance(value, pd.DataFrame) else value
        for name, value in vars(result).items()
    }
    digest = hashlib.sha256(json.dumps(outputs, sort_keys=True).encode()).hexdigest()
    print(
        json.dumps(
            dict(
                seconds=elapsed,
                peak_mib=peak,
                executions=len(result.executions),
                digest=digest,
            )
        )
    )


if __name__ == "__main__":
    main()
