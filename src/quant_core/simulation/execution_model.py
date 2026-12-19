"""Pure price/limit matching; the coordinator commits resulting events."""

from __future__ import annotations

import math
from dataclasses import dataclass

from quant_core.accounting.fill import Fill
from quant_core.simulation.clock import MarketEvent, MarketPhase
from quant_core.simulation.order_queue import OrderSide, QueuedOrder
from quant_core.simulation.strategy import AccountSnapshot


@dataclass(frozen=True)
class ExecutionEvent:
    execution_id: str
    order_id: str
    fill: Fill | None = None
    rejection_reason: str | None = None


@dataclass(frozen=True)
class PriceExecutionModel:
    """Fill open/close and OHLC stop orders under explicit price assumptions."""

    buy_fee_rate: float = 0.0
    sell_fee_rate: float = 0.0
    whole_shares: bool = True

    def __post_init__(self) -> None:
        if any(
            not math.isfinite(rate) or rate < 0
            for rate in (self.buy_fee_rate, self.sell_fee_rate)
        ):
            raise ValueError("Fee rates must be finite and nonnegative")

    def execute(
        self,
        event: MarketEvent,
        orders: tuple[QueuedOrder, ...],
        account: AccountSnapshot,
    ) -> tuple[ExecutionEvent, ...]:
        if event.phase not in (
            MarketPhase.OPEN_EXECUTION,
            MarketPhase.INTRADAY_EXECUTION,
            MarketPhase.CLOSE_EXECUTION,
            MarketPhase.POST_CLOSE_EXECUTION,
        ):
            return ()
        prices = (
            event.session.open_prices
            if event.phase == MarketPhase.OPEN_EXECUTION
            else event.session.close_prices
        )
        cash = account.cash
        holdings = dict(account.holdings)
        events = []
        for order in sorted(
            orders,
            key=lambda item: (item.request.side != OrderSide.SELL, item.order_id),
        ):
            request = order.request
            quantity = order.remaining_quantity
            if event.phase == MarketPhase.INTRADAY_EXECUTION:
                if request.stop_price is None:
                    continue
                if (
                    event.session.high_prices is None
                    or event.session.low_prices is None
                ):
                    raise ValueError(
                        "Stop execution requires explicit daily high and low"
                    )
                opening = float(event.session.open_prices[request.asset])
                if request.side == OrderSide.SELL:
                    if opening <= request.stop_price:
                        price = opening
                    elif event.session.low_prices[request.asset] <= request.stop_price:
                        price = request.stop_price
                    else:
                        continue
                elif opening >= request.stop_price:
                    price = opening
                elif event.session.high_prices[request.asset] >= request.stop_price:
                    price = request.stop_price
                else:
                    continue
            else:
                price = float(prices[request.asset])
            if request.limit_price is not None and (
                (request.side == OrderSide.BUY and price > request.limit_price)
                or (request.side == OrderSide.SELL and price < request.limit_price)
            ):
                continue
            execution_id = f"execution-{event.sequence}-{order.order_id}"
            fee_rate = (
                self.buy_fee_rate
                if request.side == OrderSide.BUY
                else self.sell_fee_rate
            )
            fee = quantity * price * fee_rate
            if self.whole_shares and not float(quantity).is_integer():
                events.append(
                    ExecutionEvent(
                        execution_id,
                        order.order_id,
                        rejection_reason="fractional_quantity",
                    )
                )
                continue
            if (
                request.side == OrderSide.SELL
                and quantity > holdings[request.asset] + 1e-9
            ):
                events.append(
                    ExecutionEvent(
                        execution_id,
                        order.order_id,
                        rejection_reason="insufficient_holdings",
                    )
                )
                continue
            if request.side == OrderSide.BUY and quantity * price + fee > cash + 1e-9:
                events.append(
                    ExecutionEvent(
                        execution_id,
                        order.order_id,
                        rejection_reason="insufficient_cash",
                    )
                )
                continue
            signed_quantity = quantity if request.side == OrderSide.BUY else -quantity
            fill = Fill(
                session=event.time,
                asset=request.asset,
                quantity=signed_quantity,
                price=price,
                reason="strategy_order",
                phase=event.phase.value,
                fee=fee,
                reference_price=price,
                order_id=order.order_id,
                execution_id=execution_id,
                lot_id=request.lot_id,
                metadata=request.metadata or {},
            )
            cash -= signed_quantity * price + fee
            holdings[request.asset] += signed_quantity
            events.append(ExecutionEvent(execution_id, order.order_id, fill=fill))
        return tuple(events)
