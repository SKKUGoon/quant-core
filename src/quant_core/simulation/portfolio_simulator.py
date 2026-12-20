"""Composition root for the event-driven backtest kernel."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from copy import deepcopy
from dataclasses import asdict

import pandas as pd

from quant_core.accounting.ledger import PortfolioLedger
from quant_core.accounting.lots import LotSellability
from quant_core.accounting.tax import AnnualCapitalGainsTaxEngine, CapitalGainsTaxPolicy
from quant_core.accounting.tax_management import TaxManagementMixin
from quant_core.simulation.backtest_result import BacktestResult
from quant_core.simulation.clock import (
    DecisionEvent,
    MarketEvent,
    MarketPhase,
    SimulationClock,
)
from quant_core.simulation.event_records import EventRecords
from quant_core.simulation.execution_model import ExecutionEvent, PriceExecutionModel
from quant_core.simulation.order_queue import OrderQueue, OrderSide
from quant_core.simulation.strategy import (
    AccountSnapshot,
    Strategy,
    StrategyContext,
)


class PortfolioSimulator(TaxManagementMixin):
    """Run independent strategies against one clock, queue, execution and ledger."""

    def __init__(
        self,
        clock: SimulationClock,
        strategies: Iterable[Strategy],
        initial_cash: float,
        *,
        execution_model: PriceExecutionModel | None = None,
        tax_policy: CapitalGainsTaxPolicy | None = None,
        is_lot_sellable: LotSellability | None = None,
        initial_known_closes: pd.DataFrame | None = None,
        initial_signal_closes: pd.DataFrame | None = None,
    ) -> None:
        self.clock = clock
        self.strategies = tuple(strategies)
        if not self.strategies or any(
            not isinstance(strategy, Strategy) for strategy in self.strategies
        ):
            raise ValueError("At least one Strategy implementation is required")
        if initial_cash <= 0:
            raise ValueError("Initial cash must be positive")
        self.initial_cash = initial_cash
        self.execution_model = execution_model or PriceExecutionModel()
        for strategy in self.strategies:
            required_fees = strategy.required_execution_fee_rates()
            if required_fees is not None and required_fees != (
                self.execution_model.buy_fee_rate,
                self.execution_model.sell_fee_rate,
            ):
                raise ValueError(
                    "Strategy fee assumptions differ from the execution model"
                )
        if tax_policy is not None and tax_policy.currency != clock.sessions[0].currency:
            raise ValueError(
                "Tax currency requires an explicit FX model when it differs from market currency"
            )
        self.tax_policy = tax_policy
        self.is_lot_sellable = is_lot_sellable
        if initial_known_closes is not None and (
            initial_known_closes.empty
            or not isinstance(initial_known_closes.index, pd.DatetimeIndex)
            or initial_known_closes.index.tz is None
            or initial_known_closes.index.has_duplicates
            or not initial_known_closes.index.is_monotonic_increasing
            or initial_known_closes.index[-1] >= clock.sessions[0].open_at
            or set(initial_known_closes.columns) != set(clock.sessions[0].close_prices)
            or (initial_known_closes.dropna(how="all") <= 0).any().any()
        ):
            raise ValueError(
                "Initial known closes must have known assets, positive observed prices and precede the first session"
            )
        self.initial_known_closes = (
            None if initial_known_closes is None else initial_known_closes.copy()
        )
        if initial_signal_closes is not None and (
            initial_known_closes is None
            or not initial_signal_closes.index.equals(initial_known_closes.index)
            or set(initial_signal_closes.columns) != set(initial_known_closes.columns)
            or (initial_signal_closes <= 0).any().any()
        ):
            raise ValueError(
                "Initial signal closes must align with known market closes"
            )
        self.initial_signal_closes = (
            None if initial_signal_closes is None else initial_signal_closes.copy()
        )

    @staticmethod
    def _account_snapshot(
        ledger: PortfolioLedger, prices: Mapping[str, float]
    ) -> AccountSnapshot:
        return AccountSnapshot(
            cash=ledger.strategy_cash,
            holdings=ledger.holdings.to_dict(),
            portfolio_value=ledger.total_value(prices),
            open_lots=deepcopy(ledger.get_open_lots()),
        )

    def run(self) -> BacktestResult:
        strategies = tuple(strategy.fresh() for strategy in self.strategies)
        if any(
            fresh is original for fresh, original in zip(strategies, self.strategies)
        ):
            raise ValueError("Strategy.fresh() must return an independent instance")
        ledger = PortfolioLedger(
            self.clock.sessions[0].close_prices, self.is_lot_sellable
        )
        ledger.deposit_cash(self.initial_cash)
        queue = OrderQueue()
        records = EventRecords()
        tax = (
            None
            if self.tax_policy is None
            else AnnualCapitalGainsTaxEngine(self.tax_policy)
        )
        known_closes = (
            pd.DataFrame(columns=list(self.clock.sessions[0].close_prices), dtype=float)
            if self.initial_known_closes is None
            else self.initial_known_closes.copy()
        )
        known_signal_closes = (
            known_closes
            if self.initial_signal_closes is None
            else self.initial_signal_closes.copy()
        )
        last_prices = dict(self.clock.sessions[0].open_prices)
        prior_year: int | None = None
        for event in self.clock.events():
            paid_dividend_amount = 0.0
            paid_dividends_by_asset: dict[str, float] = {}
            if event.phase == MarketPhase.PRE_OPEN_DECISION:
                # Separate signal history before any split that treats the two prices differently.
                if (
                    known_signal_closes is known_closes
                    and event.session.signal_closes is not None
                ):
                    known_signal_closes = known_closes.copy()
                for asset, factor in event.session.split_factors.items():
                    if factor == 1:
                        continue
                    adjusted = queue.adjust_open_orders_for_split(asset, factor)
                    records.record_orders(event.time, adjusted)
                    if asset in known_closes:
                        known_closes[asset] = known_closes[asset] / factor
                        if (
                            known_signal_closes is not known_closes
                            and event.session.signal_closes is None
                        ):
                            known_signal_closes[asset] = (
                                known_signal_closes[asset] / factor
                            )
                    last_prices[asset] /= factor
                ledger.apply_splits(
                    event.time,
                    pd.Series(event.session.split_factors).reindex(
                        ledger.holdings.index, fill_value=0.0
                    ),
                )
                for dividend in event.session.dividend_events:
                    amount = ledger.accrue_dividend(dividend)
                    records.dividends.append(
                        {
                            "time": event.time,
                            "event_id": dividend.event_id,
                            "asset": dividend.asset,
                            "accrued": amount,
                        }
                    )
                paid_dividends = ledger.pay_due_dividends(event.time)
                paid_dividend_amount = float(paid_dividends.sum())
                paid_dividends_by_asset = paid_dividends.to_dict()
                if paid_dividend_amount > 0:
                    records.dividends.append(
                        {"time": event.time, "paid": paid_dividend_amount}
                    )
                if event.session.external_cash_flow:
                    ledger.deposit_cash(event.session.external_cash_flow)
                    records.cash_flows.append(
                        {"time": event.time, "amount": event.session.external_cash_flow}
                    )
                local_date = (
                    event.time.date()
                    if tax is None
                    else event.time.tz_convert(tax.policy.calendar_timezone).date()
                )
                if (
                    tax is not None
                    and prior_year is not None
                    and local_date.year != prior_year
                    and prior_year in tax.realized_by_year
                ):
                    tax.finalize_tax_year(prior_year)
                prior_year = local_date.year
                for year, amount in self.pay_due_annual_tax(tax, local_date, ledger):
                    records.tax.append(
                        {"time": event.time, "year": year, "amount": amount}
                    )
            if event.phase == MarketPhase.OPEN_EXECUTION:
                last_prices = dict(event.session.open_prices)
            elif event.phase in (
                MarketPhase.CLOSE_EXECUTION,
                MarketPhase.POST_CLOSE_DECISION,
                MarketPhase.POST_CLOSE_EXECUTION,
            ):
                last_prices = dict(event.session.close_prices)
            for expired in queue.expire_orders(event.time):
                records.record_orders(event.time, (expired,))
            if event.phase in (
                MarketPhase.OPEN_EXECUTION,
                MarketPhase.INTRADAY_EXECUTION,
                MarketPhase.CLOSE_EXECUTION,
                MarketPhase.POST_CLOSE_EXECUTION,
            ):
                ledger, queue, tax, records = self._execute_and_commit(
                    event, ledger, queue, tax, records, last_prices
                )
                if event.phase == MarketPhase.CLOSE_EXECUTION:
                    ledger.mark_lot_high_water(last_prices)
            if event.phase == MarketPhase.POST_CLOSE_DECISION:
                known_closes.loc[event.time, :] = pd.Series(event.session.close_prices)
                if known_signal_closes is not known_closes:
                    known_signal_closes.loc[event.time, :] = pd.Series(
                        event.session.close_prices
                        if event.session.signal_closes is None
                        else event.session.signal_closes
                    )
            for strategy_index, strategy in enumerate(strategies):
                if event.phase not in strategy.subscriptions():
                    continue
                context = StrategyContext(
                    event=DecisionEvent.from_market_event(event),
                    account=self._account_snapshot(ledger, last_prices),
                    known_closes=known_closes.copy(),
                    known_signal_closes=known_signal_closes.copy(),
                    open_orders=queue.snapshot_open_orders(),
                    paid_dividends=paid_dividend_amount,
                    paid_dividends_by_asset=paid_dividends_by_asset,
                    committed_fills=tuple(records.committed_fills),
                )
                decision = strategy.decide(context)
                decision_id = f"decision-{event.sequence}-{strategy_index}"
                if any(
                    request.submitted_at != event.time for request in decision.orders
                ):
                    raise ValueError(
                        "Strategy order submission time must equal decision event time"
                    )
                for order_id in decision.cancel_order_ids:
                    records.record_orders(
                        event.time, (queue.request_cancellation(order_id),)
                    )
                created = queue.enqueue_orders(decision_id, decision.orders)
                records.record_decision(
                    decision_id, event.time, type(strategy).__name__, decision
                )
                records.record_orders(event.time, created)
            records.record_snapshot(
                event.time,
                event.phase.value,
                self._account_snapshot(ledger, last_prices),
                tax_liability=0.0 if tax is None else tax.outstanding_liability(),
            )
        for expired in queue.expire_orders(
            self.clock.sessions[-1].close_at + pd.Timedelta(nanoseconds=1)
        ):
            records.record_orders(self.clock.sessions[-1].close_at, (expired,))
        final_year = (
            self.clock.sessions[-1].close_at.year
            if tax is None
            else self.clock.sessions[-1]
            .close_at.tz_convert(tax.policy.calendar_timezone)
            .year
        )
        if (
            tax is not None
            and final_year in tax.realized_by_year
            and self.clock.sessions[-1]
            .close_at.tz_convert(tax.policy.calendar_timezone)
            .date()
            >= pd.Timestamp(f"{final_year}-12-31").date()
        ):
            tax.finalize_tax_year(final_year)
        return BacktestResult.from_records(
            records,
            tax,
            pd.DataFrame(asdict(lot) for lot in ledger.get_open_lots()),
            pd.DataFrame(ledger.lot_transactions),
            self.initial_cash,
        )

    def _execute_and_commit(
        self,
        event: MarketEvent,
        ledger: PortfolioLedger,
        queue: OrderQueue,
        tax: AnnualCapitalGainsTaxEngine | None,
        records: EventRecords,
        prices: Mapping[str, float],
    ) -> tuple[
        PortfolioLedger, OrderQueue, AnnualCapitalGainsTaxEngine | None, EventRecords
    ]:
        eligible = queue.claim_eligible_orders(event.time, event.phase)
        # A rejected sale must neither consume holdings nor fund a later order.
        # Each match sees only the fills the ledger has actually accepted.
        next_ledger, next_queue, next_tax = ledger, queue, tax
        changed = []
        committed_events: list[ExecutionEvent] = []
        for order in sorted(
            eligible,
            key=lambda item: (item.request.side != OrderSide.SELL, item.order_id),
        ):
            proposed = self.execution_model.execute(
                event, (order,), self._account_snapshot(next_ledger, prices)
            )
            if proposed and next_queue is queue:
                next_ledger = ledger._copy_for_settlement()
                next_queue = queue.copy_for_settlement()
                next_tax = deepcopy(tax)
            for item in proposed:
                if item.order_id != order.order_id:
                    raise ValueError(
                        "Execution model returned an event for another order"
                    )
                if item.fill is not None:
                    before = len(next_ledger.lot_transactions)
                    try:
                        next_ledger.settle_fills((item.fill,))
                    except ValueError as error:
                        item = ExecutionEvent(
                            item.execution_id,
                            item.order_id,
                            rejection_reason=str(error),
                        )
                    else:
                        self.record_committed_sale_allocations(
                            next_tax, tuple(next_ledger.lot_transactions[before:])
                        )
                changed.append(
                    next_queue.apply_execution_event(
                        item.execution_id,
                        item.order_id,
                        quantity=abs(item.fill.quantity)
                        if item.fill is not None
                        else 0.0,
                        rejected=item.fill is None,
                    )
                )
                committed_events.append(item)
        records.record_executions(event.time, tuple(committed_events), tuple(changed))
        records.record_orders(event.time, tuple(changed))
        return next_ledger, next_queue, next_tax, records
