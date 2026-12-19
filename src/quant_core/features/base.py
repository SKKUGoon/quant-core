"""Calculation contracts and observation loaders."""

import math
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping, Sequence
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, FiniteFloat

from quant_core.features.value import FeatureValue

if TYPE_CHECKING:
    from psycopg import Connection


class FeatureSignal[T](BaseModel):
    model_config = ConfigDict(frozen=True)
    state: FeatureValue[T]
    importance: FiniteFloat
    score: FiniteFloat | None


class Feature[ValueT, StateT](ABC):
    """Let implementations choose their comparison, ordering and revision policy.

    StateT may be a continuous score, an enum regime or a structured state.
    History can include multiple inputs through a typed ValueT payload.
    evaluate preserves input order and every eligible revision/duplicate.
    """

    def decode_observation(self, row: Mapping[str, Any]) -> FeatureValue[ValueT]:
        """Map a source row when this Feature supports tabular inputs."""
        raise NotImplementedError(
            f"{type(self).__name__} must define its observation mapping"
        )

    def from_rows(
        self, rows: Iterable[Mapping[str, Any]]
    ) -> tuple[FeatureValue[ValueT], ...]:
        return tuple(self.decode_observation(row) for row in rows)

    def from_csv(self, path: Path) -> tuple[FeatureValue[ValueT], ...]:
        return self.from_rows(
            pd.read_csv(path, dtype=str, keep_default_na=False).to_dict("records")
        )

    def from_parquet(self, path: Path) -> tuple[FeatureValue[ValueT], ...]:
        try:
            frame = pd.read_parquet(path)
        except ImportError as error:
            raise ImportError(
                "Install quant-core[parquet] to read Parquet observations"
            ) from error
        return self.from_rows(frame.to_dict("records"))

    def from_sql(
        self, connection: "Connection", query: str, parameters: Sequence[Any] = ()
    ) -> tuple[FeatureValue[ValueT], ...]:
        """Execute a caller-supplied SELECT with bound parameters on a read-only connection."""
        try:
            from psycopg.rows import dict_row
        except ModuleNotFoundError as error:
            raise ImportError(
                "Install quant-core[postgres] to read SQL observations"
            ) from error

        with closing(connection.cursor(row_factory=dict_row)) as cursor:
            cursor.execute(query, parameters)
            return self.from_rows(cursor)

    def evaluate(
        self,
        history: Sequence[FeatureValue[ValueT]],
        as_of: datetime,
    ) -> FeatureValue[StateT]:
        if as_of.tzinfo is None or as_of.utcoffset() is None:
            raise ValueError("as_of must be timezone-aware")
        decision_at = as_of.astimezone(UTC)
        available_history = tuple(
            observation
            for observation in history
            if observation.reported_at < decision_at
            and observation.evaluated_at <= decision_at
        )
        state = self.calculate_state(available_history, decision_at)
        if state.evaluated_at != decision_at or state.reported_at >= decision_at:
            raise ValueError(
                "State must be evaluated as of the decision using a strictly earlier release"
            )
        return state

    def directional_score(self, state: FeatureValue[StateT]) -> float | None:
        """Positive buys, negative sells, zero holds. None indicates warm-up."""
        if isinstance(state.value, (float, int)):
            return float(state.value)
        raise NotImplementedError("Define a directional score for structured states")

    def signal(
        self, history: Sequence[FeatureValue[ValueT]], as_of: datetime
    ) -> FeatureSignal[StateT]:
        state = self.evaluate(history, as_of)
        weight = self.calc_feature_importance(state, as_of)
        if not math.isfinite(weight) or weight < 0:
            raise ValueError("Feature importance must be finite and nonnegative")
        raw = self.directional_score(state)
        return FeatureSignal(
            state=state, importance=weight, score=None if raw is None else raw * weight
        )

    def validate(
        self,
        history: Sequence[FeatureValue[ValueT]],
        adjusted_close: pd.Series,
        *,
        decision_times: pd.DatetimeIndex,
        horizons: tuple[int, ...] = (1, 3, 5, 20),
    ) -> pd.DataFrame:
        """Replay decisions and label each score with subsequent close-to-close returns.

        Supply consecutive target trading sessions. Each decision precedes its
        entry close. Sell accuracy measures a subsequent decline of the target.
        """
        closes = adjusted_close.index
        for times in (closes, decision_times):
            if (
                not isinstance(times, pd.DatetimeIndex)
                or times.tz is None
                or times.hasnans
                or not times.is_unique
                or not times.is_monotonic_increasing
            ):
                raise ValueError(
                    "Expected strictly increasing timezone-aware timestamps"
                )
        if (
            len(closes) == 0
            or len(closes) != len(decision_times)
            or not (decision_times < closes).all()
            or not (decision_times[1:] >= closes[:-1]).all()
        ):
            raise ValueError("Each session needs a decision preceding its entry close")
        if (
            not horizons
            or any(type(h) is not int or h < 1 for h in horizons)
            or len(set(horizons)) != len(horizons)
        ):
            raise ValueError("Supply distinct positive integer horizons")
        prices = adjusted_close.astype(float)
        if not np.isfinite(prices).all() or (prices <= 0).any():
            raise ValueError("Supply complete positive adjusted closes")
        scores = [self.signal(history, time).score for time in decision_times]
        result = pd.DataFrame(
            {"decision_at": decision_times, "score": scores}, index=closes
        )
        result["action"] = [
            "unavailable"
            if s is None
            else "buy"
            if s > 0
            else "sell"
            if s < 0
            else "hold"
            for s in scores
        ]
        for horizon in horizons:
            result[f"return_{horizon}"] = prices.shift(-horizon) / prices - 1
        return result

    @abstractmethod
    def calculate_state(
        self,
        history: tuple[FeatureValue[ValueT], ...],
        as_of: datetime,
    ) -> FeatureValue[StateT]:
        """Return the state with its meaningful reference and release anchors."""
        ...

    @abstractmethod
    def calc_feature_importance(
        self,
        value: FeatureValue[StateT],
        as_of: datetime,
    ) -> float:
        """Calculate temporal weight from the state and its reference/release times.

        The implementation defines the weight's scale and temporal policy.
        Store any additional required input dates in a typed state payload.
        """
        ...
