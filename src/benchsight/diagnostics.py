"""Exact response-weighted diagnostics from prediction-distinct sufficient statistics."""
import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, logit


def prediction_metrics(probability, mean, variance, count, *, diagnostics=False):
    p, y, v, n = (np.asarray(x, dtype=float) for x in (probability, mean, variance, count))
    if p.ndim != 1 or not len(p) or not (p.shape == y.shape == v.shape == n.shape):
        raise ValueError("Prediction statistics must be aligned and nonempty")
    if not all(np.isfinite(a).all() for a in (p, y, v, n)) or (n <= 0).any() or ((p < 0) | (p > 1)).any() or ((y < 0) | (y > 1)).any() or (v < 0).any():
        raise ValueError("Invalid prediction statistics")
    w = n / n.sum()
    pbar, ybar = float(w @ p), float(w @ y)
    brier = float(w @ (v + (p - y)**2))
    flat = float(w @ (v + (pbar - y)**2))
    bins = np.minimum((p * 10).astype(int), 9)
    ece = sum(abs(float(np.sum(w[bins == k] * (p[bins == k] - y[bins == k])))) for k in range(10))
    result = {"brier": brier, "ece": ece, "flat_brier": flat,
              "item_gain": flat - brier, "mean_prediction": pbar, "mean_outcome": ybar}
    if not diagnostics:
        return result
    variance_y = float(w @ (v + (y - ybar)**2))
    variance_p = float(w @ ((p - pbar)**2))
    covariance = float(w @ ((p - pbar) * (y - ybar)))
    # AUC is computed from positive/negative counts at each score. Fractional
    # means here summarize repeated binary responses, not graded targets.
    binary = np.allclose(v, y * (1 - y), atol=1e-10)
    positive, negative = n * y, n * (1 - y)
    auc = np.nan
    if binary and positive.sum() > 0 and negative.sum() > 0:
        unique, inverse = np.unique(p, return_inverse=True)
        pos = np.bincount(inverse, weights=positive, minlength=len(unique))
        neg = np.bincount(inverse, weights=negative, minlength=len(unique))
        auc = float(np.sum(pos * (np.cumsum(neg) - 0.5 * neg)) / (positive.sum() * negative.sum()))
    z = logit(np.clip(p, 1e-12, 1 - 1e-12))
    if ybar <= 0 or ybar >= 1:
        oracle = np.full(len(p), ybar)
    else:
        delta = brentq(lambda value: float(w @ expit(z + value) - ybar), -100, 100)
        oracle = expit(z + delta)
    result.update({
        "auc": auc, "auc_defined": bool(np.isfinite(auc)),
        "outcome_variance": variance_y, "squared_mean_bias": (pbar - ybar)**2,
        "prediction_variance": variance_p, "prediction_outcome_covariance": covariance,
        "decomposition_brier": variance_y + (pbar - ybar)**2 + variance_p - 2 * covariance,
        "oracle_rate_corrected_brier": float(w @ (v + (oracle - y)**2)),
    })
    return result
