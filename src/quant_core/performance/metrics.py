"""Performance series built from committed event-engine account snapshots."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from quant_core.simulation.backtest_result import BacktestResult


def daily_account_performance(result: BacktestResult) -> pd.DataFrame:
    """Return daily NAV, external funding, and cash-flow-neutral TWR."""
    final_phase = (
        "post_close_execution"
        if result.balances.phase.eq("post_close_execution").any()
        else "post_close_decision"
    )
    balances = result.balances.loc[result.balances.phase.eq(final_phase)].copy()
    if balances.empty:
        raise ValueError("Backtest has no completed daily account snapshots")
    balances.index = (
        pd.DatetimeIndex(pd.to_datetime(balances.time)).tz_localize(None).normalize()
    )
    if balances.index.has_duplicates:
        raise ValueError("Daily account snapshots contain duplicate dates")
    flows = pd.Series(0.0, index=balances.index)
    for row in result.cash_flows.itertuples(index=False):
        day = pd.Timestamp(row.time).tz_localize(None).normalize()
        flows.loc[day] += float(row.amount)
    nav = balances.after_tax_nav.astype(float)
    previous_nav = nav.shift().fillna(result.initial_cash)
    daily_return = nav.div(previous_nav.add(flows)).sub(1.0)
    if not np.isfinite(daily_return).all() or (daily_return <= -1).any():
        raise ValueError(
            "Backtest daily returns cannot be computed from account values"
        )
    return pd.DataFrame(
        {
            "nav": nav,
            "flow": flows,
            "contributed": result.initial_cash + flows.cumsum(),
            "daily_return": daily_return,
            "twr_index": (1.0 + daily_return).cumprod(),
        },
        index=balances.index,
    )


def performance_metrics(
    daily: pd.DataFrame,
    benchmark_returns: pd.Series | None = None,
) -> dict[str, float]:
    """Calculate TWR risk metrics with zero risk-free return by declaration."""
    returns = daily.daily_return.astype(float)
    growth = (1.0 + returns).cumprod()
    elapsed_days = max((daily.index[-1] - daily.index[0]).days, 1)
    elapsed_years = elapsed_days / 365.25
    cagr = float(growth.iloc[-1] ** (1.0 / elapsed_years) - 1.0)
    drawdown = growth.div(growth.cummax().clip(lower=1.0)).sub(1.0)
    volatility = float(returns.std(ddof=1))
    downside = float(np.sqrt(np.mean(np.minimum(returns.to_numpy(), 0.0) ** 2)))
    sharpe = (
        math.nan
        if not volatility
        else float(returns.mean() / volatility * np.sqrt(252))
    )
    sortino = (
        math.nan if not downside else float(returns.mean() / downside * np.sqrt(252))
    )
    beta = math.nan
    treynor = math.nan
    if benchmark_returns is not None:
        benchmark = benchmark_returns.reindex(daily.index)
        aligned = pd.concat([returns, benchmark], axis=1).dropna()
        variance = float(aligned.iloc[:, 1].var(ddof=1))
        if len(aligned) > 1 and variance > 0:
            beta = float(aligned.iloc[:, 0].cov(aligned.iloc[:, 1]) / variance)
            if abs(beta) > 1e-12:
                treynor = cagr / beta
    return {
        "cumulative_return": float(growth.iloc[-1] - 1.0),
        "cagr": cagr,
        "mdd": float(drawdown.min()),
        "sharpe": sharpe,
        "sortino": sortino,
        "beta": beta,
        "treynor": treynor,
        "final_nav": float(daily.nav.iloc[-1]),
        "contributed": float(daily.contributed.iloc[-1]),
        "trading_days": float(len(daily)),
    }


def period_daily_performance(daily: pd.DataFrame, year: int) -> pd.DataFrame:
    """Return a year's daily rows with its own starting TWR index."""
    period = daily.loc[daily.index.year == year].copy()
    period["twr_index"] = (1.0 + period.daily_return).cumprod()
    return period
