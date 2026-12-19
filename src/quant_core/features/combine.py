"""Point-in-time equal weighting of standardized daily feature scores."""

import numpy as np
import pandas as pd


def combine_z_scores(scores: pd.DataFrame, window: int = 252) -> pd.DataFrame:
    """Use the preceding window of aligned decision sessions for each column."""
    if (
        window < 2
        or scores.empty
        or not scores.columns.is_unique
        or "combined" in scores
    ):
        raise ValueError(
            "Supply named feature columns and a window of at least two sessions"
        )
    if not scores.index.is_unique or not scores.index.is_monotonic_increasing:
        raise ValueError("Decision sessions must be unique and chronological")
    history = scores.shift(1).rolling(window)
    deviation = history.std(ddof=1)
    standardized = (scores - history.mean()) / deviation.replace(0, np.nan)
    return standardized.assign(combined=standardized.mean(axis=1, skipna=False))
