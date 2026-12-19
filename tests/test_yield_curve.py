from datetime import UTC, datetime

from quant_core.features import FeatureValue
from quant_core.features.yield_curve import TreasuryYield, YieldCurveFeature


def test_spread_uses_latest_common_date_and_only_published_revisions():
    def at(day):
        return datetime(2026, 1, day, tzinfo=UTC)

    def row(series, rate, day, release):
        return FeatureValue[TreasuryYield](
            value=TreasuryYield(series=series, percent=rate),
            effective_at=at(day),
            reported_at=at(release),
            evaluated_at=at(release),
        )

    history = (
        row("DGS2", 4.25, 1, 2),
        row("DGS10", 4.0, 1, 3),
        row("DGS10", 4.5, 1, 5),
        row("DGS2", 4.1, 4, 4),
    )
    feature = YieldCurveFeature()
    initial = feature.evaluate(history, at(5))
    assert initial.value.model_dump(mode="json", exclude_none=True) == {
        "spread_bp": -25,
        "regime": "inverted",
    }
    assert (initial.effective_at, initial.reported_at, initial.evaluated_at) == (
        at(1),
        at(3),
        at(5),
    )
    assert feature.calc_feature_importance(initial, at(5)) == 1
    assert feature.evaluate(history, at(6)).value.spread_bp == 25


def test_sql_csv_and_parquet_inputs_agree(tmp_path):
    from unittest.mock import MagicMock

    import pandas as pd
    from psycopg import Connection

    at = "2026-11-06T14:10:22Z"
    rows = [
        {
            "series_id": series,
            "value": rate,
            "effective_at": "2026-11-04T00:00:00Z",
            "reported_at": at,
            "evaluated_at": at,
        }
        for series, rate in (("DGS2", 4.58), ("DGS10", 4.9))
    ]
    frame = pd.DataFrame(rows)
    frame.to_csv(tmp_path / "rates.csv", index=False)
    frame.to_parquet(tmp_path / "rates.parquet", index=False)
    feature = YieldCurveFeature()
    connection = MagicMock(spec=Connection)
    cursor = connection.cursor.return_value
    cursor.__iter__.return_value = iter(rows)
    sql = feature.from_sql(
        connection, "SELECT * FROM rates WHERE series_id <> %s", ("DFF",)
    )
    cursor.execute.assert_called_once_with(
        "SELECT * FROM rates WHERE series_id <> %s", ("DFF",)
    )
    cursor.close.assert_called_once()
    assert (
        sql
        == feature.from_csv(tmp_path / "rates.csv")
        == feature.from_parquet(tmp_path / "rates.parquet")
    )
    state = feature.evaluate(sql, datetime(2026, 11, 7, tzinfo=UTC))
    assert state.value.spread_bp == 32
