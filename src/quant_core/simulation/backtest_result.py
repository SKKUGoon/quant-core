"""Result assembled from committed events after a simulation run."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from quant_core.accounting.tax import AnnualCapitalGainsTaxEngine
from quant_core.simulation.event_records import EventRecords


@dataclass(frozen=True)
class BacktestResult:
    decisions: pd.DataFrame
    orders: pd.DataFrame
    executions: pd.DataFrame
    balances: pd.DataFrame
    annual_taxes: pd.DataFrame
    tax_payments: pd.DataFrame
    cash_flows: pd.DataFrame
    dividends: pd.DataFrame
    open_lots: pd.DataFrame
    lot_transactions: pd.DataFrame
    tax_liability: float
    tax_enabled: bool
    initial_cash: float

    @property
    def after_tax_nav(self) -> float:
        return float(self.balances.iloc[-1]["portfolio_value"]) - self.tax_liability

    @property
    def total_return(self) -> float:
        final_phase = (
            "post_close_execution"
            if (self.balances.phase == "post_close_execution").any()
            else "post_close_decision"
        )
        post_close = self.balances.loc[self.balances.phase == final_phase]
        flow_by_day = {}
        if not self.cash_flows.empty:
            for row in self.cash_flows.itertuples():
                day = pd.Timestamp(row.time).date()
                flow_by_day[day] = flow_by_day.get(day, 0.0) + float(row.amount)
        previous = self.initial_cash
        growth = 1.0
        for row in post_close.itertuples():
            beginning = previous + flow_by_day.get(pd.Timestamp(row.time).date(), 0.0)
            if beginning <= 0:
                raise ValueError("Return requires positive beginning account value")
            current = float(row.after_tax_nav)
            growth *= current / beginning
            previous = current
        return growth - 1.0

    def compare_before_after_tax(
        self, before_tax_result: BacktestResult
    ) -> pd.DataFrame:
        if before_tax_result.tax_enabled or not self.tax_enabled:
            raise ValueError("Comparison requires tax-enabled and tax-disabled runs")
        before = before_tax_result.balances[
            ["time", "phase", "portfolio_value"]
        ].rename(columns={"portfolio_value": "before_tax_value"})
        after = self.balances[["time", "phase", "after_tax_nav"]]
        comparison = before.merge(after, on=["time", "phase"], validate="one_to_one")
        if len(comparison) != len(self.balances) or len(comparison) != len(
            before_tax_result.balances
        ):
            raise ValueError("Tax comparison runs have different market timelines")
        return comparison

    @classmethod
    def from_records(
        cls,
        records: EventRecords,
        tax_engine: AnnualCapitalGainsTaxEngine | None,
        open_lots: pd.DataFrame,
        lot_transactions: pd.DataFrame,
        initial_cash: float,
    ) -> BacktestResult:
        return cls(
            pd.DataFrame(records.decisions),
            pd.DataFrame(records.orders),
            pd.DataFrame(records.executions),
            pd.DataFrame(records.balances),
            pd.DataFrame(() if tax_engine is None else tax_engine.annual_rows()),
            pd.DataFrame(records.tax),
            pd.DataFrame(records.cash_flows),
            pd.DataFrame(records.dividends),
            open_lots,
            lot_transactions,
            0.0 if tax_engine is None else tax_engine.outstanding_liability(),
            tax_engine is not None,
            initial_cash,
        )
