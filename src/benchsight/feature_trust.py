"""Controlled subject functions and post-fit item trust, with nested selection.

V2 implementation remains unchanged. Item centering uses training outcomes only
through the already fitted coefficients and training response-count weights.
"""
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
import hashlib
import itertools
import json

import numpy as np

from .baselines import BetaBinomialBaseline
from .rasch import training_targets
from .rasch_study import Candidate, RaschStudy, digest, dump, write_json


SUBJECT_MODES = ("none", "config_time", "full")
ITEM_SCALES = (0., .25, .5, .75, 1.)


@dataclass(frozen=True)
class TrustCandidate(Candidate):
    scope: str = "categorical"
    metadata: bool = False
    l2: float = .1
    multiplier: float = 10.
    representation: str = "semantic"
    subject_mode: str = "full"
    item_scale: float = 1.

    def __post_init__(self):
        if self.subject_mode not in SUBJECT_MODES:
            raise ValueError("Unknown subject function")
        if not np.isfinite(self.item_scale) or not 0 <= self.item_scale <= 1:
            raise ValueError("Item scale must be finite and in [0, 1]")
        if self.calibration != "identity" or self.adaptation != "map":
            raise ValueError("Controlled trust study fixes identity calibration and MAP")

    def groups(self):
        omitted = {
            "none": {"subject_identity", "subject_config", "subject_time"},
            "config_time": {"subject_identity"},
            "full": set(),
        }[self.subject_mode]
        return tuple(g for g in super().groups() if g not in omitted)


def choose_trust(scores, tolerance=.0001):
    valid = [s for s in scores if s.get("valid") and np.isfinite(s["alc"])]
    if not valid:
        raise RuntimeError("No valid trust candidates; inspect failure records")
    best = min(s["alc"] for s in valid)
    tied = [s for s in valid if s["alc"] <= best + tolerance]
    return min(tied, key=lambda s: (
        SUBJECT_MODES.index(s["candidate"]["subject_mode"]),
        s["candidate"]["item_scale"],
    ))


def scaled_model(model, item_scale, mean_difficulty):
    """Return a prediction-ready copy, preserving kappa=1 exactly.

    c - (1-kappa)*m + f - kappa*b
      = (c-m) + f - kappa*(b-m).
    The copy's ordinary API also rescales acquired-input logits consistently.
    """
    result = deepcopy(model)
    result._group_cache.clear()
    result.intercept_ = model.intercept_ - (1-item_scale)*mean_difficulty
    result.coef_ = {
        group: values.copy() * (1 if group.startswith("subject_") else item_scale)
        for group, values in model.coef_.items()
    }
    result.trust_ = {"item_scale": item_scale, "training_mean_difficulty": mean_difficulty}
    return result


class FeatureTrustStudy(RaschStudy):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._difficulty_means = {}
        write_json(self.output/"protocol.json", {
            "subject_modes": SUBJECT_MODES, "item_scales": ITEM_SCALES,
            "anchor": asdict(TrustCandidate()),
            "selection": "subject at scale=1, then scale conditional on selected subject",
            "centering": "training-pair-weighted mean difficulty",
            "scope": "conditional development study; four previously examined domains",
        })

    def features(self, ids, candidate):
        # Encoders are identical across subject removals and prediction scales.
        return super().features(ids, replace(candidate, subject_mode="full", item_scale=1.))

    def model(self, ids, candidate):
        base = replace(candidate, item_scale=1.)
        model = super().model(ids, base)
        ids = self.training_ids(ids, base)
        key = self.key(ids, base, "model")
        if key not in self._difficulty_means:
            _, encoded = self.features(ids, base)
            _, weights = training_targets(self.subset(ids))
            difficulty = np.zeros(len(weights))
            for group in model.groups:
                if group.startswith("item_"):
                    block = encoded[group]
                    difficulty += np.asarray(block.matrix @ model.coef_[group]).ravel()[block.row_indices]
            self._difficulty_means[key] = float(weights @ difficulty)
        return scaled_model(model, candidate.item_scale, self._difficulty_means[key])

    def select_trust(self, parent_ids):
        parent_ids = self.training_ids(parent_ids, TrustCandidate())
        path = self.output/"selections"/digest(self.provenance(parent_ids))/"trust.json"
        if path.exists():
            return json.loads(path.read_text())
        scores = [
            self.score(parent_ids, TrustCandidate(subject_mode=subject, item_scale=scale))
            for subject, scale in itertools.product(SUBJECT_MODES, ITEM_SCALES)
        ]
        subject = choose_trust(
            [s for s in scores if s["candidate"]["item_scale"] == 1.],
            self.config.tie_tolerance,
        )
        selected = choose_trust(
            [s for s in scores if s["candidate"]["subject_mode"] == subject["candidate"]["subject_mode"]],
            self.config.tie_tolerance,
        )
        result = {"parent_ids": parent_ids, "candidates": scores,
                  "selected_subject": subject, "selected_trust": selected}
        write_json(path, result)
        return result

    def run_controlled(self):
        for benchmark in self.categorical:
            train = tuple(b for b in self.categorical if b != benchmark)
            self.progress(f"Select controlled trust; outer holdout={benchmark}")
            selection = self.select_trust(train)  # Persist before any outer scoring.
            for stage in ("subject", "trust"):
                candidate = TrustCandidate.from_dict(selection[f"selected_{stage}"]["candidate"])
                result = self.evaluate(train, candidate, benchmark,
                                       export=f"selected_{stage}", predictions=True)
                self.progress(f"{benchmark} selected_{stage}: {candidate.subject_mode}, "
                              f"kappa={candidate.item_scale}, ALC={result['alc']:.6f}")
            for subject, scale in itertools.product(SUBJECT_MODES, ITEM_SCALES):
                candidate = TrustCandidate(subject_mode=subject, item_scale=scale)
                self.evaluate(train, candidate, benchmark,
                              export=f"fixed_{subject}_k{scale:g}", predictions=False)
            # Match the earlier control's all-native-data training scope.
            control_train = tuple(b for b in self.all_ids if b != benchmark)
            control = BetaBinomialBaseline().fit(self.subset(control_train))
            self.evaluate(control_train, TrustCandidate(), benchmark, export=control.name,
                          control=control, predictions=False)
            self.report()
        selection = self.select_trust(self.categorical)
        candidate = TrustCandidate.from_dict(selection["selected_trust"]["candidate"])
        model = self.model(self.categorical, candidate)
        dump(self.output/"stage_a_model.joblib", model)
        write_json(self.output/"stage_a_model_manifest.json", {
            "selection": selection["selected_trust"], "subject_selection": selection["selected_subject"],
            "artifact_sha256": hashlib.sha256((self.output/"stage_a_model.joblib").read_bytes()).hexdigest(),
            "scope": "Stage A all-public fit; selection score is not outer performance",
            **self.manifest,
        })
