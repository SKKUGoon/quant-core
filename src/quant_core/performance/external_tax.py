"""Account-independent capital-gains tax costs from committed FIFO sales."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from quant_core.accounting.tax import AnnualCapitalGainsTaxEngine, CapitalGainsTaxPolicy
from quant_core.performance.metrics import daily_account_performance
from quant_core.simulation.backtest_result import BacktestResult


@dataclass(frozen=True)
class ExternalCapitalGainsTaxAnalysis:
    annual_taxes: pd.DataFrame
    external_payments: pd.DataFrame
    daily_values: pd.DataFrame


def calculate_external_capital_gains_tax(
    result: BacktestResult,
    policy: CapitalGainsTaxPolicy,
) -> ExternalCapitalGainsTaxAnalysis:
    """Assess the common tax policy without deposits, cash reserves or account debits.

    Economic NAV subtracts nominal cumulative paid and unpaid tax costs. It is
    a separate wealth measure, not the investment account's return or an XIRR.
    """
    if result.tax_enabled:
        raise ValueError(
            "External tax analysis requires a tax-disabled trading account"
        )
    daily = daily_account_performance(result)
    dates = daily.index
    engine = AnnualCapitalGainsTaxEngine(policy)
    transactions = result.lot_transactions
    sales = transactions.loc[transactions.quantity < 0].copy()
    daily_gains = pd.Series(0.0, index=dates)
    for sale in sales.sort_values("session").to_dict("records"):
        gain = engine.record_realized_gain(sale)
        local_day = (
            pd.Timestamp(sale["session"])
            .tz_convert(policy.calendar_timezone)
            .tz_localize(None)
            .normalize()
        )
        daily_gains.loc[local_day] += gain
    last_day = dates[-1].date()
    for year in engine.realized_by_year:
        if year < last_day.year:
            engine.finalize_tax_year(year)
    annual = pd.DataFrame(
        engine.annual_rows(),
        columns=["year", "realized_gain", "assessed_tax", "paid_tax", "final"],
    )
    payments = []
    for year in sorted(engine.finalized_years):
        due = policy.due_dates_by_year[year]
        eligible = dates[dates.date >= due]
        amount = engine.calculate_annual_tax(year)
        if len(eligible) and amount > 0:
            payment_day = eligible[0]
            payments.append(
                {
                    "date": payment_day,
                    "year": year,
                    "amount": amount,
                    "funding_source": "external",
                }
            )
            annual.loc[annual.year.eq(year), "paid_tax"] = amount
    payment_frame = pd.DataFrame(
        payments, columns=["date", "year", "amount", "funding_source"]
    )
    cumulative_cost = pd.Series(0.0, index=dates)
    for year in sorted(set(dates.year)):
        prior_assessed = sum(
            engine.calculate_annual_tax(prior)
            for prior in engine.realized_by_year
            if prior < year
        )
        period = daily_gains.loc[dates.year == year]
        if policy.carry_losses_forward:
            raise ValueError(
                "External daily wealth path does not implement loss carry-forward"
            )
        allowance = policy.allowance_by_year.get(year, 0.0)
        cumulative_cost.loc[period.index] = (
            prior_assessed
            + (period.cumsum() - allowance).clip(lower=0) * policy.rates_by_year[year]
        )
    paid_daily = pd.Series(0.0, index=dates)
    for payment in payments:
        paid_daily.loc[payment["date"]] += payment["amount"]
    values = pd.DataFrame(
        {
            "account_nav": daily.nav,
            "cumulative_assessed_tax": cumulative_cost,
            "external_paid_tax": paid_daily.cumsum(),
        },
        index=dates,
    )
    values["unpaid_tax_liability"] = (
        values.cumulative_assessed_tax - values.external_paid_tax
    )
    values["economic_nav"] = values.account_nav - values.cumulative_assessed_tax
    return ExternalCapitalGainsTaxAnalysis(annual, payment_frame, values)
