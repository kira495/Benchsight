"""Training-fold calibration and uncertainty-aware scalar pair adaptation."""
from dataclasses import dataclass

import numpy as np
from scipy.integrate import quad_vec
from scipy.optimize import minimize
from scipy.special import expit


@dataclass(frozen=True)
class AffineCalibration:
    intercept: float = 0.0
    slope: float = 1.0
    kind: str = "identity"

    def transform(self, logits):
        return self.intercept + self.slope * np.asarray(logits, dtype=float)

    @classmethod
    def fit(cls, logits, outcomes, weights):
        z, y, w = (np.asarray(a, dtype=float) for a in (logits, outcomes, weights))
        if z.ndim != 1 or z.shape != y.shape or z.shape != w.shape or not len(z):
            raise ValueError("Calibration arrays must be aligned and nonempty")
        if not all(np.isfinite(a).all() for a in (z, y, w)) or (w < 0).any() or w.sum() <= 0 or ((y < 0) | (y > 1)).any():
            raise ValueError("Invalid calibration values")
        w = w / w.sum()

        def objective(x):
            calibrated = x[0] + x[1] * z
            residual = w * (expit(calibrated) - y)
            penalty = np.array([x[0], x[1] - 1])
            loss = w @ (np.logaddexp(0, calibrated) - y * calibrated) + 0.0005 * (penalty @ penalty)
            grad = np.array([residual.sum(), residual @ z]) + 0.001 * penalty
            return float(loss), grad

        result = minimize(objective, [0.0, 1.0], jac=True, method="L-BFGS-B",
                          bounds=[(-4, 4), (0.25, 4)], options={"ftol": 1e-12, "gtol": 1e-8})
        if not result.success or not np.isfinite(result.x).all():
            raise RuntimeError(f"Calibration failed: {result.message}")
        return cls(float(result.x[0]), float(result.x[1]), "affine")


def adapted_probabilities(target_logits, label_logits, outcomes, prior_sd, method="map"):
    from .rasch import pair_offset

    z, base, y = (np.asarray(a, dtype=float) for a in (target_logits, label_logits, outcomes))
    if z.ndim != 1 or base.ndim != 1 or base.shape != y.shape:
        raise ValueError("Expected aligned, one-dimensional prediction arrays")
    if not all(np.isfinite(a).all() for a in (z, base, y)) or not np.isfinite(prior_sd) or prior_sd <= 0:
        raise ValueError("Non-finite prediction values or invalid prior")
    if ((y < 0) | (y > 1)).any():
        raise ValueError("Acquired outcomes must lie in [0, 1]")
    mode = pair_offset(base, y, prior_sd)
    if method == "map":
        return expit(z + mode)
    if method != "posterior":
        raise ValueError(f"Unknown adaptation method: {method}")
    if not len(z):
        return z.copy()
    probs = expit(base + mode)
    scale = float(1 / np.sqrt(1 / prior_sd**2 + np.sum(probs * (1 - probs))))

    def log_density(delta):
        values = base + delta
        return float(np.sum(y * values - np.logaddexp(0, values)) - 0.5 * (delta / prior_sd)**2)

    peak = log_density(mode)

    def integrand(t):
        delta = mode + scale * t
        density = np.exp(log_density(delta) - peak)
        return density * np.concatenate(([1.0], expit(z + delta)))

    integrated, error, info = quad_vec(integrand, -np.inf, np.inf, epsabs=1e-9,
                                      epsrel=1e-9, norm="max", limit=250, full_output=True)
    mass = integrated[0]
    if not info.success or not np.isfinite(integrated).all() or mass <= 0 or 2 * error / mass > 1e-6:
        raise RuntimeError(f"Posterior integration failed: {info.message}; error={error}")
    return np.clip(integrated[1:] / mass, 0, 1)
