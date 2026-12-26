"""Competition metrics and aggregation helpers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math

import numpy as np


BUDGETS = (0, 1, 3, 7, 15, 31)
ALC_WEIGHTS = {0: 0.1, 1: 0.2, 3: 0.2, 7: 0.2, 15: 0.2, 31: 0.1}


def _arrays(outcomes: Sequence[float], predictions: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(outcomes, dtype=float)
    p = np.asarray(predictions, dtype=float)
    if y.shape != p.shape or y.ndim != 1:
        raise ValueError("outcomes and predictions must be one-dimensional and equal length")
    if y.size == 0:
        raise ValueError("metrics require at least one outcome")
    if not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError("metrics require finite outcomes and predictions")
    if ((y < 0) | (y > 1)).any() or ((p < 0) | (p > 1)).any():
        raise ValueError("outcomes and predictions must lie in [0, 1]")
    return y, p


def brier_score(outcomes: Sequence[float], predictions: Sequence[float]) -> float:
    """Mean squared response-prediction error."""

    y, p = _arrays(outcomes, predictions)
    return float(np.mean(np.square(p - y)))


def calibration_ece(
    outcomes: Sequence[float], predictions: Sequence[float], *, bins: int = 10
) -> float:
    """Count-weighted equal-width calibration error used as a diagnostic."""

    if bins <= 0:
        raise ValueError("bins must be positive")
    y, p = _arrays(outcomes, predictions)
    indices = np.minimum((p * bins).astype(int), bins - 1)
    total = 0.0
    for index in range(bins):
        selected = indices == index
        if selected.any():
            total += float(selected.mean()) * abs(float(p[selected].mean() - y[selected].mean()))
    return total


def brier_alc(scores_by_budget: Mapping[int, float]) -> float:
    """Weighted Brier area under the log-budget learning curve."""

    missing = set(BUDGETS) - set(scores_by_budget)
    extra = set(scores_by_budget) - set(BUDGETS)
    if missing or extra:
        raise ValueError(f"Expected budgets {BUDGETS}; missing={sorted(missing)}, extra={sorted(extra)}")
    result = 0.0
    for budget in BUDGETS:
        value = float(scores_by_budget[budget])
        if not math.isfinite(value):
            raise ValueError("ALC scores must be finite")
        result += ALC_WEIGHTS[budget] * value
    return float(result)
