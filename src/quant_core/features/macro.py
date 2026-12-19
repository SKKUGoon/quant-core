"""Calculate the macro_v1 decision vector using historical session conventions."""

from datetime import datetime, time
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from quant_core.features.combine import combine_z_scores
from quant_core.features.equity_risk_premium import EquityRiskPremiumFeature
from quant_core.features.yield_curve import YieldCurveFeature

NY = ZoneInfo("America/New_York")


def calculate_macro_history(
    sessions: pd.DatetimeIndex, prices: pd.Series, rates: pd.DataFrame
) -> pd.DataFrame:
    """Session dates are local, midnight-naive. Prices are complete adjusted closes.

    Use paired Treasury observations strictly before each decision session.
    """
    if (
        len(sessions) < 506
        or not sessions.is_unique
        or not sessions.is_monotonic_increasing
    ):
        raise ValueError("Need 506 or more ordered unique US market sessions")
    prices = prices.reindex(sessions[:-1])
    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError("Missing or invalid SPY adjusted close")
    pairs = rates[["DGS2", "DGS10"]].dropna().sort_index()
    if not pairs.index.is_unique or not np.isfinite(pairs).all().all():
        raise ValueError("Invalid Treasury history")
    ten_year = rates.DGS10.dropna().sort_index()
    curve = YieldCurveFeature()
    premium = EquityRiskPremiumFeature()
    market_returns = 100 * prices.pct_change(252, fill_method=None)
    rows = []
    for day, prior in zip(sessions[253:], sessions[252:-1]):
        window = pairs.iloc[: pairs.index.searchsorted(day, side="left")].tail(21)
        if len(window) != 21 or (prior - window.index[-1]).days > 7:
            raise ValueError(f"Incomplete Treasury history at {day.date()}")
        decisions = datetime.combine(day, time(9), NY)
        observations = []
        for period, short, long in window.itertuples():
            stamp = datetime.combine(period, time(23), NY)
            for series, value in (("DGS2", short), ("DGS10", long)):
                observations.append(
                    {
                        "series_id": series,
                        "value": value,
                        "effective_at": stamp,
                        "reported_at": stamp,
                        "evaluated_at": stamp,
                    }
                )
        curve_score = curve.signal(curve.from_rows(observations), decisions).score
        stamp = datetime.combine(prior, time(23), NY)
        observation = premium.decode_observation(
            {
                "market_return_pct": market_returns.at[prior],
                "treasury_yield_pct": ten_year.asof(prior),
                "effective_at": stamp,
                "reported_at": stamp,
                "evaluated_at": stamp,
            }
        )
        premium_score = premium.signal((observation,), decisions).score
        rows.append(
            (day, prior.date(), window.index[-1].date(), curve_score, premium_score)
        )
    raw = pd.DataFrame(
        rows, columns=["day", "spy_date", "curve_date", "curve_raw", "premium_raw"]
    ).set_index("day")
    z = combine_z_scores(raw[["curve_raw", "premium_raw"]]).rename(
        columns={
            "curve_raw": "curve_z",
            "premium_raw": "premium_z",
            "combined": "combined_z",
        }
    )
    return raw.join(z).dropna()
