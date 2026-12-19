"""Shared market data types."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime

import pandas as pd


@dataclass(frozen=True, slots=True)
class Bar:
    """One value for one asset over a half-open data interval."""

    asset: str
    start: pd.Timestamp | datetime
    end: pd.Timestamp | datetime
    known_time: pd.Timestamp | datetime
    value: float
    group: str | None = None

    def __post_init__(self) -> None:
        asset = str(self.asset).strip()
        group = None if self.group is None else str(self.group).strip()
        start = pd.Timestamp(self.start)
        end = pd.Timestamp(self.end)
        known_time = pd.Timestamp(self.known_time)
        value = float(self.value)

        if not asset:
            raise ValueError("asset is required.")
        if group == "":
            raise ValueError("bar group must be non-empty when provided.")
        if start.tzinfo is None or end.tzinfo is None or known_time.tzinfo is None:
            raise ValueError("bar start, end, and known_time must be timezone-aware.")
        if start >= end:
            raise ValueError("bar start must be before bar end.")
        if not math.isfinite(value):
            raise ValueError("bar value must be finite.")

        object.__setattr__(self, "asset", asset)
        object.__setattr__(self, "group", group)
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)
        object.__setattr__(self, "known_time", known_time)
        object.__setattr__(self, "value", value)


__all__ = ["Bar"]
