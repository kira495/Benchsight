"""Sanity baselines for cold-start response prediction."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import math
import re
from typing import Callable, Iterable

import numpy as np
import pandas as pd

from .data import CanonicalDataset, SUBJECT_FIELDS


@dataclass(frozen=True)
class AcquiredLabel:
    """One revealed outcome and its visible canonical input."""

    input: dict[str, object]
    outcome: float


class Baseline(ABC):
    """Minimal fit/predict interface used by the offline simulator."""

    name = "baseline"

    def fit(self, training: CanonicalDataset) -> "Baseline":
        return self

    @abstractmethod
    def predict(self, target: dict[str, object], labeled: list[AcquiredLabel]) -> float:
        raise NotImplementedError

    def predict_many(
        self, targets: Iterable[dict[str, object]], labeled: list[AcquiredLabel]
    ) -> list[float]:
        """Optional batch fast path; scalar baselines retain identical behavior."""
        return [self.predict(target, labeled) for target in targets]


def _clip_probability(value: float) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("Baseline produced a non-finite prediction")
    return min(1.0, max(0.0, value))


def _pair_means(training: CanonicalDataset) -> pd.DataFrame:
    """One response-weighted mean per public subject–benchmark pair."""

    responses = training.responses
    pairs = (
        responses.groupby(["benchmark_id", "subject_id"], sort=False)["response"]
        .mean()
        .rename("pair_mean")
        .reset_index()
    )
    attributes = training.inputs[
        ["benchmark_id", "subject_id", "normalized_name", "provider"]
    ].drop_duplicates(["benchmark_id", "subject_id"])
    return pairs.merge(
        attributes, on=["benchmark_id", "subject_id"], how="left", validate="one_to_one"
    )


def _normal(value: object) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip().lower())


def model_family(name: object, provider: object = "") -> str:
    """Extract a deliberately coarse, deterministic model-family token."""

    text = _normal(name)
    provider_tokens = set(re.findall(r"[a-z]+", _normal(provider)))
    tokens = re.findall(r"[a-z]+(?:\d+[a-z]*)?|\d+(?:\.\d+)?", text)
    tokens = [token for token in tokens if token not in provider_tokens]
    known = {
        "claude",
        "deepseek",
        "gemini",
        "glm",
        "gpt",
        "grok",
        "internvl",
        "llama",
        "mistral",
        "o1",
        "o3",
        "o4",
        "qwen",
    }
    for token in tokens:
        base = re.sub(r"\d.*$", "", token)
        if token in known or base in known:
            return base or token
    lexical = [token for token in tokens if not re.fullmatch(r"\d+(?:\.\d+)?", token)]
    return " ".join(lexical[:2])


class ConstantBaseline(Baseline):
    name = "constant_0_5"

    def predict(self, target: dict[str, object], labeled: list[AcquiredLabel]) -> float:
        return 0.5


class GlobalMeanBaseline(Baseline):
    name = "pair_equal_global_mean"

    def __init__(self) -> None:
        self.mean = 0.5

    def fit(self, training: CanonicalDataset) -> "GlobalMeanBaseline":
        pairs = _pair_means(training)
        self.mean = float(pairs["pair_mean"].mean()) if len(pairs) else 0.5
        return self

    def predict(self, target: dict[str, object], labeled: list[AcquiredLabel]) -> float:
        return _clip_probability(self.mean)


class ProviderFamilyMeanBaseline(GlobalMeanBaseline):
    name = "provider_family_mean"

    def __init__(self) -> None:
        super().__init__()
        self.provider_means: dict[str, float] = {}
        self.family_means: dict[tuple[str, str], float] = {}

    def fit(self, training: CanonicalDataset) -> "ProviderFamilyMeanBaseline":
        pairs = _pair_means(training)
        self.mean = float(pairs["pair_mean"].mean()) if len(pairs) else 0.5
        pairs["provider_key"] = pairs["provider"].map(_normal)
        pairs["family_key"] = [
            model_family(name, provider)
            for name, provider in zip(pairs["normalized_name"], pairs["provider"])
        ]
        self.provider_means = (
            pairs[pairs["provider_key"].ne("")]
            .groupby("provider_key")["pair_mean"]
            .mean()
            .astype(float)
            .to_dict()
        )
        family_rows = pairs[pairs["family_key"].ne("")]
        self.family_means = (
            family_rows.groupby(["provider_key", "family_key"])["pair_mean"]
            .mean()
            .astype(float)
            .to_dict()
        )
        return self

    def predict(self, target: dict[str, object], labeled: list[AcquiredLabel]) -> float:
        provider = _normal(target.get("provider", ""))
        family = model_family(target.get("normalized_name", ""), provider)
        if family and (provider, family) in self.family_means:
            return _clip_probability(self.family_means[(provider, family)])
        if provider in self.provider_means:
            return _clip_probability(self.provider_means[provider])
        return _clip_probability(self.mean)


class SubjectMeanBaseline(ProviderFamilyMeanBaseline):
    name = "cross_benchmark_subject_mean"

    def __init__(self) -> None:
        super().__init__()
        self.subject_means: dict[str, float] = {}

    def fit(self, training: CanonicalDataset) -> "SubjectMeanBaseline":
        super().fit(training)
        pairs = _pair_means(training)
        pairs["subject_key"] = pairs["normalized_name"].map(_normal)
        self.subject_means = (
            pairs[pairs["subject_key"].ne("")]
            .groupby("subject_key")["pair_mean"]
            .mean()
            .astype(float)
            .to_dict()
        )
        return self

    def predict(self, target: dict[str, object], labeled: list[AcquiredLabel]) -> float:
        subject = _normal(target.get("normalized_name", ""))
        if subject in self.subject_means:
            return _clip_probability(self.subject_means[subject])
        return super().predict(target, labeled)


def _matching_labels(
    target: dict[str, object], labeled: Iterable[AcquiredLabel]
) -> list[AcquiredLabel]:
    benchmark = str(target.get("benchmark_id", ""))
    # The runtime does not expose subject_id to predict(). Match on exactly the
    # visible subject dictionary, as the public empirical-mean baseline does.
    subject = tuple(str(target.get(field, "")) for field in SUBJECT_FIELDS)
    return [
        label
        for label in labeled
        if str(label.input.get("benchmark_id", "")) == benchmark
        and tuple(str(label.input.get(field, "")) for field in SUBJECT_FIELDS) == subject
    ]


class EmpiricalMeanBaseline(Baseline):
    name = "random_acquisition_empirical_mean"

    def predict(self, target: dict[str, object], labeled: list[AcquiredLabel]) -> float:
        matching = _matching_labels(target, labeled)
        if not matching:
            return 0.5
        return _clip_probability(float(np.mean([label.outcome for label in matching])))


class BetaBinomialBaseline(GlobalMeanBaseline):
    name = "random_acquisition_beta_binomial"

    def __init__(self, concentration: float = 4.0) -> None:
        super().__init__()
        if concentration <= 0:
            raise ValueError("concentration must be positive")
        self.concentration = float(concentration)

    def predict(self, target: dict[str, object], labeled: list[AcquiredLabel]) -> float:
        matching = _matching_labels(target, labeled)
        successes = sum(label.outcome for label in matching)
        numerator = self.concentration * self.mean + successes
        denominator = self.concentration + len(matching)
        return _clip_probability(numerator / denominator)


def _logit(probability: float) -> float:
    p = min(1.0 - 1e-6, max(1e-6, float(probability)))
    return math.log(p / (1.0 - p))


def _sigmoid(value: float) -> float:
    if value >= 0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)


class LogitOffsetBaseline(Baseline):
    name = "subject_prior_logit_offset"

    def __init__(self, prior_sd: float = 1.0) -> None:
        if prior_sd <= 0:
            raise ValueError("prior_sd must be positive")
        self.prior_sd = float(prior_sd)
        self.base = SubjectMeanBaseline()

    def fit(self, training: CanonicalDataset) -> "LogitOffsetBaseline":
        self.base.fit(training)
        return self

    def _offset(self, labels: list[AcquiredLabel]) -> float:
        if not labels:
            return 0.0
        base_logits = [_logit(self.base.predict(label.input, [])) for label in labels]
        delta = 0.0
        precision = 1.0 / (self.prior_sd * self.prior_sd)
        for _ in range(30):
            probabilities = [_sigmoid(value + delta) for value in base_logits]
            gradient = sum(
                label.outcome - probability
                for label, probability in zip(labels, probabilities)
            ) - precision * delta
            hessian = -sum(p * (1.0 - p) for p in probabilities) - precision
            step = gradient / hessian
            delta -= step
            if abs(step) < 1e-10:
                break
        return delta

    def predict(self, target: dict[str, object], labeled: list[AcquiredLabel]) -> float:
        matching = _matching_labels(target, labeled)
        base = self.base.predict(target, [])
        return _clip_probability(_sigmoid(_logit(base) + self._offset(matching)))


BASELINE_FACTORIES: dict[str, Callable[[], Baseline]] = {
    ConstantBaseline.name: ConstantBaseline,
    GlobalMeanBaseline.name: GlobalMeanBaseline,
    ProviderFamilyMeanBaseline.name: ProviderFamilyMeanBaseline,
    SubjectMeanBaseline.name: SubjectMeanBaseline,
    EmpiricalMeanBaseline.name: EmpiricalMeanBaseline,
    BetaBinomialBaseline.name: BetaBinomialBaseline,
    LogitOffsetBaseline.name: LogitOffsetBaseline,
}


def make_baselines(names: Iterable[str] | None = None) -> list[Baseline]:
    """Instantiate the requested sanity baselines in deterministic order."""

    selected = list(names) if names is not None else list(BASELINE_FACTORIES)
    unknown = [name for name in selected if name not in BASELINE_FACTORIES]
    if unknown:
        raise ValueError(f"Unknown baselines: {unknown}; choices={list(BASELINE_FACTORIES)}")
    return [BASELINE_FACTORIES[name]() for name in selected]
