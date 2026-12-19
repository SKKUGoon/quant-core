import numpy as np
import pandas as pd

from quant_core.features import calculate_macro_history
from quant_core.market import Bar, MarketData


def test_revision_is_visible_only_after_its_known_time() -> None:
    start = pd.Timestamp("2026-01-05", tz="UTC")
    end = start + pd.Timedelta(days=1)
    revision = end + pd.Timedelta(hours=2)
    later = revision + pd.Timedelta(seconds=1)
    history = MarketData(
        [
            Bar("rate", start, end, revision, 4.25),
            Bar("rate", start, end, end, 4.0),
        ]
    )
    snapshots = history.snapshot_frame([revision, later])
    assert snapshots.value.tolist() == [4.0, 4.25]


def test_macro_v1_matches_pre_extraction_warmup_and_scores() -> None:
    sessions = pd.bdate_range("2020-01-01", periods=620)
    rng = np.random.default_rng(13)
    rates = pd.DataFrame(
        rng.normal(4, 0.2, (len(sessions), 2)),
        columns=["DGS2", "DGS10"],
        index=sessions,
    )
    returns = rng.normal(0.001, 0.01, len(sessions))
    prices = pd.Series(100 * np.exp(returns.cumsum()), index=sessions)
    scores = calculate_macro_history(sessions, prices, rates)

    assert scores.shape == (115, 7)
    assert scores.index.equals(sessions[505:])
    np.testing.assert_allclose(
        scores.combined_z.iloc[[0, -1]],
        [-0.6301335716872052, 1.3794250927066005],
        rtol=0,
        atol=1e-12,
    )
