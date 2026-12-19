"""US Treasury 10-year minus 2-year constant-maturity yield spread."""

from collections.abc import Mapping
from datetime import datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, FiniteFloat

from quant_core.features.base import Feature
from quant_core.features.value import FeatureValue


class TreasuryYield(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    series: Literal["DGS2", "DGS10"]
    percent: FiniteFloat


class CurveRegime(StrEnum):
    INVERTED = "inverted"
    FLAT = "flat"
    POSITIVE = "positive"


class YieldCurveState(BaseModel):
    model_config = ConfigDict(frozen=True)
    spread_bp: FiniteFloat
    regime: CurveRegime
    short_change_bp: float | None = None
    long_change_bp: float | None = None


class YieldCurveFeature(Feature[TreasuryYield, YieldCurveState]):
    def __init__(self, lookback: int = 20) -> None:
        if type(lookback) is not int or lookback < 1:
            raise ValueError(
                "Lookback must be a positive number of paired observations"
            )
        self.lookback = lookback

    def directional_score(self, state: FeatureValue[YieldCurveState]) -> float | None:
        short, long = state.value.short_change_bp, state.value.long_change_bp
        if short is None or long is None:
            return None
        if short < 0 and short < long <= 0:
            return long - short
        if short > 0 and short > long >= 0:
            return long - short
        return 0.0

    def decode_observation(self, row: Mapping[str, Any]) -> FeatureValue[TreasuryYield]:
        """Decode one DGS2 or DGS10 observation with explicitly supplied timing."""
        return FeatureValue[TreasuryYield](
            value=TreasuryYield(series=row["series_id"], percent=row["value"]),
            effective_at=row["effective_at"],
            reported_at=row["reported_at"],
            evaluated_at=row["evaluated_at"],
        )

    def calculate_state(
        self, history: tuple[FeatureValue[TreasuryYield], ...], as_of: datetime
    ) -> FeatureValue[YieldCurveState]:
        by_period: dict[datetime, dict[str, FeatureValue[TreasuryYield]]] = {}
        for row in history:
            if row.effective_at > as_of:
                continue
            legs = by_period.setdefault(row.effective_at, {})
            previous = legs.get(row.value.series)
            if previous is None or row.reported_at > previous.reported_at:
                legs[row.value.series] = row
            elif (
                row.reported_at == previous.reported_at and row.value != previous.value
            ):
                raise ValueError("Conflicting Treasury yields for the same release")
        complete = [period for period, legs in by_period.items() if len(legs) == 2]
        if not complete:
            raise ValueError("No common observation date for DGS2 and DGS10")
        period = max(complete)
        short, long = by_period[period]["DGS2"], by_period[period]["DGS10"]
        spread = round((long.value.percent - short.value.percent) * 100, 8)
        regime = (
            CurveRegime.POSITIVE
            if spread > 0
            else CurveRegime.INVERTED
            if spread < 0
            else CurveRegime.FLAT
        )
        releases = [short.reported_at, long.reported_at]
        short_change = long_change = None
        if len(complete) > self.lookback:
            prior = by_period[sorted(complete)[-1 - self.lookback]]
            short_change = round(
                100 * (short.value.percent - prior["DGS2"].value.percent), 8
            )
            long_change = round(
                100 * (long.value.percent - prior["DGS10"].value.percent), 8
            )
            releases.extend(row.reported_at for row in prior.values())
        return FeatureValue[YieldCurveState](
            value=YieldCurveState(
                spread_bp=spread,
                regime=regime,
                short_change_bp=short_change,
                long_change_bp=long_change,
            ),
            effective_at=period,
            reported_at=max(releases),
            evaluated_at=as_of,
        )

    def calc_feature_importance(
        self, value: FeatureValue[YieldCurveState], as_of: datetime
    ) -> float:
        """Unit weight for the first trial, pending calibration of time decay."""
        if as_of < value.evaluated_at:
            raise ValueError("Cannot weight a state before evaluation")
        return 1.0
