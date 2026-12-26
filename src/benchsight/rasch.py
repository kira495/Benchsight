"""Feature-conditioned Rasch model with soft labels and online pair adaptation.

p = sigmoid(intercept + ability(subject) - difficulty(item) + pair_offset)

Training minimizes pair-equal mean soft cross-entropy plus L2 regularization.
The optimizer operates on factored sparse blocks, never a replicated dense
subject/item matrix. Discrimination is fixed at one. The learned scalar scores
are predictive parameters, not independently identified measures of ability.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict, dataclass
from typing import Iterable
import warnings

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import expit, logit

from .baselines import AcquiredLabel, Baseline, _matching_labels
from .calibration import AffineCalibration, adapted_probabilities
from .data import CanonicalDataset, ITEM_FIELDS, SUBJECT_FIELDS
from .features import EncodedBlock, FEATURE_GROUPS, GROUP_FIELDS, FeatureConfig, RaschFeatures, clean


@dataclass(frozen=True)
class RaschConfig:
    l2: float = 0.001
    prior_sd: float = 1.0
    max_iter: int = 300
    adapt: bool = True
    group_penalties: tuple[tuple[str, float], ...] = ()
    adaptation_method: str = "map"

    def __post_init__(self) -> None:
        if not np.isfinite(self.l2) or self.l2 <= 0:
            raise ValueError("l2 must be finite and positive")
        if not np.isfinite(self.prior_sd) or self.prior_sd <= 0:
            raise ValueError("prior_sd must be finite and positive")
        if self.max_iter < 1:
            raise ValueError("max_iter must be positive")
        if self.adaptation_method not in ("map", "posterior"):
            raise ValueError("Unknown adaptation method")
        if len(dict(self.group_penalties)) != len(self.group_penalties) or any(
            not np.isfinite(value) or value <= 0 for _, value in self.group_penalties
        ):
            raise ValueError("Group penalties must be unique, finite and positive")


def training_targets(training: CanonicalDataset) -> tuple[np.ndarray, np.ndarray]:
    """Aggregate soft outcomes; preserve trial weight *within* equal-weight pairs."""
    inputs = training.inputs
    if inputs.empty:
        raise ValueError("Cannot fit Rasch on an empty training dataset")
    y = inputs["response_mean"].to_numpy(dtype=float)
    counts = inputs["response_count"].to_numpy(dtype=float)
    if not np.isfinite(y).all() or ((y < 0) | (y > 1)).any():
        raise ValueError("Training outcomes must be finite and in [0, 1]")
    if not np.isfinite(counts).all() or (counts <= 0).any():
        raise ValueError("Response counts must be finite and positive")
    totals = inputs.groupby(["benchmark_id", "subject_id"])["response_count"].transform("sum")
    weights = counts / totals.to_numpy(dtype=float)
    return y, weights / weights.sum()


def pair_offset(base_logits: np.ndarray, outcomes: np.ndarray, prior_sd: float) -> float:
    """Unique MAP intercept update under a zero-mean Gaussian prior.

The bracket is guaranteed by |sum(y-p)| <= n, avoiding unbounded Newton
steps for an all-success/all-failure acquisition prefix.
"""
    if len(outcomes) == 0:
        return 0.0
    if base_logits.shape != outcomes.shape or not np.isfinite(outcomes).all() or ((outcomes < 0) | (outcomes > 1)).any():
        raise ValueError("Acquired outcomes must align with logits and lie in [0, 1]")
    precision = 1.0 / prior_sd**2
    bound = len(outcomes) / precision + 1.0
    return float(brentq(
        lambda delta: float(np.sum(outcomes - expit(base_logits + delta)) - precision * delta),
        -bound, bound, xtol=1e-10,
    ))


class FeatureRaschModel(Baseline):
    name = "feature_rasch"

    def __init__(
        self, *, groups=FEATURE_GROUPS, config: RaschConfig = RaschConfig(),
        feature_config: FeatureConfig = FeatureConfig(), name: str | None = None,
    ) -> None:
        self.groups = tuple(groups)
        self.config = config
        self.feature_config = feature_config
        self.features = RaschFeatures(self.groups, feature_config)
        self.coef_: dict[str, np.ndarray] = {}
        self.intercept_ = 0.0
        self.fit_diagnostics_: dict = {}
        self.calibration_ = AffineCalibration()
        self._group_cache: dict[str, OrderedDict[tuple, float]] = {}
        if name is not None:
            self.name = name

    def fit(self, training: CanonicalDataset) -> "FeatureRaschModel":
        records = training.inputs.to_dict("records")
        training_targets(training)  # Validate before fitting vocabulary.
        features = RaschFeatures(self.groups, self.feature_config)
        encoded = features.fit_transform(records)
        return self.fit_encoded(training, features, encoded)

    def fit_encoded(
        self, training: CanonicalDataset, features: RaschFeatures,
        encoded: dict[str, EncodedBlock],
    ) -> "FeatureRaschModel":
        """Reuse training-only vectorizers across independently refitted ablations."""
        y, weights = training_targets(training)
        if not set(self.groups).issubset(encoded) or not set(self.groups).issubset(features.groups):
            raise ValueError("Missing encoded feature groups")
        self.features = features
        slices = {}
        size = 1
        for group in self.groups:
            block = encoded[group]
            if len(block.row_indices) != len(y):
                raise ValueError("Encoded rows do not align with training inputs")
            slices[group] = slice(size, size + block.matrix.shape[1])
            size += block.matrix.shape[1]

        penalties = np.full(size, self.config.l2)
        penalties[0] = 0.0
        for group, multiplier in self.config.group_penalties:
            if group in slices:
                penalties[slices[group]] *= multiplier

        def objective(parameters):
            logits = np.full(len(y), parameters[0])
            for group in self.groups:
                block = encoded[group]
                sign = 1 if group.startswith("subject_") else -1
                logits += sign * np.asarray(block.matrix @ parameters[slices[group]]).ravel()[block.row_indices]
            residual = weights * (expit(logits) - y)
            gradient = np.zeros_like(parameters)
            gradient[0] = residual.sum()
            for group in self.groups:
                block = encoded[group]
                sign = 1 if group.startswith("subject_") else -1
                unique_residual = np.bincount(block.row_indices, weights=residual, minlength=block.matrix.shape[0])
                gradient[slices[group]] = sign * np.asarray(block.matrix.T @ unique_residual).ravel()
            loss = float(weights @ (np.logaddexp(0, logits) - y * logits))
            loss += 0.5 * float(parameters @ (penalties * parameters))
            gradient += penalties * parameters
            return loss, gradient

        initial = np.zeros(size)
        initial[0] = logit(np.clip(weights @ y, 1e-6, 1 - 1e-6))
        fitted = minimize(
            objective, initial, jac=True, method="L-BFGS-B",
            options={"maxiter": self.config.max_iter, "ftol": 1e-10, "gtol": 1e-6},
        )
        if not np.isfinite(fitted.x).all() or not np.isfinite(fitted.fun):
            raise RuntimeError("Rasch optimization produced non-finite parameters")
        self.intercept_ = float(fitted.x[0])
        self.coef_ = {group: fitted.x[section].copy() for group, section in slices.items()}
        self._group_cache.clear()
        self.calibration_ = AffineCalibration()
        self.fit_diagnostics_ = {
            "converged": bool(fitted.success), "message": str(fitted.message),
            "iterations": int(fitted.nit), "objective": float(fitted.fun),
            "gradient_max_abs": float(np.abs(fitted.jac).max()),
            "training_inputs": len(y), "training_responses": int(training.inputs["response_count"].sum()),
            "training_pairs": int(training.inputs[["benchmark_id", "subject_id"]].drop_duplicates().shape[0]),
            "features_by_group": {group: encoded[group].matrix.shape[1] for group in self.groups},
            "groups": list(self.groups), "config": asdict(self.config),
        }
        if not fitted.success:
            warnings.warn(f"{self.name}: optimizer did not converge: {fitted.message}", RuntimeWarning)
        return self

    def logits_encoded(self, encoded: dict[str, EncodedBlock], count: int) -> np.ndarray:
        logits = np.full(count, self.intercept_)
        for group in self.groups:
            block = encoded[group]
            sign = 1 if group.startswith("subject_") else -1
            logits += sign * np.asarray(block.matrix @ self.coef_[group]).ravel()[block.row_indices]
        return logits

    def cache_encoded(self, records: list[dict], encoded: dict[str, EncodedBlock]) -> None:
        """Warm pure feature-score caches with already transformed evaluation data.

        This consumes neither outcomes nor corpus statistics from evaluation.
        Ablations can reuse the same training-vocabulary feature matrices.
        """
        for group in self.groups:
            block = encoded[group]
            if len(block.row_indices) != len(records):
                raise ValueError("Encoded evaluation rows do not align")
            values = np.asarray(block.matrix @ self.coef_[group]).ravel()
            keys = [tuple(clean(record.get(field)) for field in GROUP_FIELDS[group]) for record in records]
            cache = self._group_cache.setdefault(group, OrderedDict())
            for key, index in zip(keys, block.row_indices):
                cache[key] = float(values[index])
                if len(cache) > 8192:
                    cache.popitem(last=False)

    def base_logits(self, targets: Iterable[dict]) -> np.ndarray:
        if not self.fit_diagnostics_:
            raise RuntimeError("Fit FeatureRaschModel before predicting")
        records = list(targets)
        logits = np.full(len(records), self.intercept_)
        # Cache subject and item contributions separately: new subjects reuse
        # item scores. Anonymous IDs/response columns never enter these keys.
        for group in self.groups:
            keys = [tuple(clean(record.get(field)) for field in GROUP_FIELDS[group]) for record in records]
            cache = self._group_cache.setdefault(group, OrderedDict())
            missing = {key: record for key, record in zip(keys, records) if key not in cache}
            fresh = {}
            if missing:
                block = self.features.blocks[group].encode(list(missing.values()))
                values = np.asarray(block.matrix @ self.coef_[group]).ravel()[block.row_indices]
                fresh = dict(zip(missing, map(float, values)))
            values = np.asarray([fresh[key] if key in fresh else cache[key] for key in keys])
            logits += (1 if group.startswith("subject_") else -1) * values
            for key, value in zip(keys, values):
                cache[key] = float(value)
                cache.move_to_end(key)
                if len(cache) > 8192:
                    cache.popitem(last=False)
        return logits

    def predict_many(self, targets: Iterable[dict], labeled: list[AcquiredLabel] | None = None) -> list[float]:
        records = list(targets)
        logits = self.calibration_.transform(self.base_logits(records))
        if not self.config.adapt:
            return expit(logits).tolist()
        if not labeled and self.config.adaptation_method == "map":
            return expit(logits).tolist()
        groups = {}
        for index, target in enumerate(records):
            key = tuple(str(target.get(field, "")) for field in ("benchmark_id", *SUBJECT_FIELDS))
            groups.setdefault(key, []).append(index)
        predictions = np.empty(len(records))
        for indices in groups.values():
            matching = _matching_labels(records[indices[0]], labeled or [])
            label_logits = self.calibration_.transform(self.base_logits([label.input for label in matching]))
            predictions[indices] = adapted_probabilities(
                logits[indices], label_logits, [label.outcome for label in matching],
                self.config.prior_sd, self.config.adaptation_method,
            )
        return predictions.tolist()

    def predict(self, target: dict, labeled: list[AcquiredLabel] | None = None) -> float:
        return self.predict_many([target], labeled)[0]

    def predict_input(self, input: list[dict], labeled: list | None = None) -> float:
        """Competition-facing adapter: [subject, item], [[input, outcome], ...]."""
        def flatten(pair):
            subject, item = pair
            return {
                **{field: clean(subject.get(field)) for field in SUBJECT_FIELDS},
                **{field: clean(item.get(field)) for field in ITEM_FIELDS},
            }

        return self.predict(flatten(input), [
            AcquiredLabel(flatten(pair), float(outcome)) for pair, outcome in (labeled or [])
        ])

    def __getstate__(self) -> dict:
        state = dict(self.__dict__)
        # Artifacts store learned features/weights, not cached evaluation inputs.
        state["_group_cache"] = {}
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        if "calibration_" not in state:
            self.calibration_ = AffineCalibration()
        self._group_cache = {}
