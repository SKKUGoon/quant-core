"""Historical equity return premium in annual percentage points."""

from collections.abc import Mapping
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, FiniteFloat

from quant_core.features.base import Feature
from quant_core.features.value import FeatureValue


class EquityBondReturns(BaseModel):
    """As-of joined market trailing annual return and 10-year Treasury yield, in percent."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    market_return_pct: FiniteFloat
    treasury_yield_pct: FiniteFloat


class EquityRiskPremiumFeature(Feature[EquityBondReturns, float]):
    def decode_observation(
        self, row: Mapping[str, Any]
    ) -> FeatureValue[EquityBondReturns]:
        return FeatureValue[EquityBondReturns](
            value=EquityBondReturns(
                market_return_pct=row["market_return_pct"],
                treasury_yield_pct=row["treasury_yield_pct"],
            ),
            effective_at=row["effective_at"],
            reported_at=row["reported_at"],
            evaluated_at=row["evaluated_at"],
        )

    def calculate_state(
        self, history: tuple[FeatureValue[EquityBondReturns], ...], as_of: datetime
    ) -> FeatureValue[float]:
        eligible = (row for row in history if row.effective_at <= as_of)
        latest = max(
            eligible, key=lambda row: (row.effective_at, row.reported_at), default=None
        )
        if latest is None:
            raise ValueError("No published equity and Treasury observation available")
        return FeatureValue[float](
            value=latest.value.market_return_pct - latest.value.treasury_yield_pct,
            effective_at=latest.effective_at,
            reported_at=latest.reported_at,
            evaluated_at=as_of,
        )

    def calc_feature_importance(
        self, value: FeatureValue[float], as_of: datetime
    ) -> float:
        return 1.0
