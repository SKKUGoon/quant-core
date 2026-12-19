import pandas as pd
import pytest

from quant_core.features.yield_curve import YieldCurveFeature


def test_curve_replay_uses_known_pairs_and_preserves_unavailable_returns():
    closes = pd.date_range("2025-01-06 21:00", periods=5, freq="B", tz="UTC")
    feature = YieldCurveFeature(lookback=1)
    history = feature.from_rows(
        [
            {
                "series_id": series,
                "value": rate,
                "effective_at": t,
                "reported_at": t,
                "evaluated_at": t,
            }
            for t, rates in zip(
                closes - pd.Timedelta(hours=3), [(4, 5), (3, 5), (4, 5), (4, 6), (4, 5)]
            )
            for series, rate in zip(("DGS2", "DGS10"), rates)
        ]
    )
    prices = pd.Series([100, 100, 110, 99, 99], index=closes)
    replay = feature.validate(
        history, prices, decision_times=closes - pd.Timedelta(hours=1)
    )
    assert replay.action.tolist() == ["unavailable", "buy", "sell", "hold", "hold"]
    assert replay.return_1.iloc[1:3].tolist() == pytest.approx([0.1, -0.1])
    assert pd.isna(replay.return_1.iloc[-1])
    with pytest.raises(ValueError):
        feature.validate(history, prices, decision_times=closes)
