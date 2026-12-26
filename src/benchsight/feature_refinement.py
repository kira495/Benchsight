"""Nested finer feature ablations, residual-led additions, gated small interactions."""
from collections import OrderedDict
from dataclasses import asdict, dataclass, replace
import hashlib
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np

from .feature_trust import TrustCandidate, scaled_model
from .rasch import RaschConfig, training_targets
from .rasch_study import RaschStudy, digest, dump, write_json
from .refined_features import (
    ADDITIONS, FINE_GROUPS, INTERACTION, PARENTS, RefinedFeatures, RefinedRaschModel,
)
from .residual_gate import GATE_THRESHOLDS, matched_residual_contrasts, summarize_gate


@dataclass(frozen=True)
class RefinedCandidate(TrustCandidate):
    added: tuple[str, ...] = ()
    interaction_penalty: float = 0.

    def __post_init__(self):
        super().__post_init__()
        if set(self.added)-set(ADDITIONS) or len(set(self.added)) != len(self.added):
            raise ValueError("Unknown/duplicate added feature group")
        if set(self.removed)-set(FINE_GROUPS) or len(set(self.removed)) != len(self.removed):
            raise ValueError("Unknown/duplicate refined removal")
        if not np.isfinite(self.interaction_penalty) or self.interaction_penalty < 0:
            raise ValueError("Interaction penalty is zero (disabled) or positive")

    def groups(self):
        omitted = set(self.removed)
        if self.subject_mode != "full":
            omitted.update(PARENTS["subject_identity"])
        if self.subject_mode == "none":
            omitted.update(PARENTS["subject_config"] + PARENTS["subject_time"])
        groups = tuple(g for g in FINE_GROUPS if g not in omitted) + tuple(self.added)
        return groups + ((INTERACTION,) if self.interaction_penalty else ())

    @classmethod
    def from_dict(cls, value):
        return cls(**dict(value, removed=tuple(value.get("removed", ())), added=tuple(value.get("added", ()))))


def backbones():
    return ([RefinedCandidate()] +
            [RefinedCandidate(removed=(g,)) for g in FINE_GROUPS] +
            [RefinedCandidate(subject_mode=s) for s in ("config_time", "none")] +
            [RefinedCandidate(added=(g,)) for g in ADDITIONS] +
            [RefinedCandidate(added=ADDITIONS)])


def choose_refined(scores, tolerance=.0001):
    valid = [s for s in scores if s.get("valid") and np.isfinite(s["alc"])]
    if not valid:
        raise RuntimeError("No valid refinement candidates")
    best = min(s["alc"] for s in valid)
    def order(score):
        c = RefinedCandidate.from_dict(score["candidate"])
        return (bool(c.interaction_penalty), -c.interaction_penalty,
                len(c.added), len(c.groups()), c.item_scale, json.dumps(asdict(c), sort_keys=True))
    return min((s for s in valid if s["alc"] <= best+tolerance), key=order)


def arm_name(candidate):
    if candidate.added:
        return "added_" + ("all" if len(candidate.added) > 1 else candidate.added[0])
    if candidate.removed:
        return "without_" + candidate.removed[0]
    return "fixed_" + candidate.subject_mode


class FeatureRefinementStudy(RaschStudy):
    def __init__(self, *args, reuse_stage_a=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.reuse_stage_a = Path(reuse_stage_a) if reuse_stage_a else None
        self.previous = None
        self._encoded_cache = OrderedDict()
        if self.reuse_stage_a:
            self.previous = json.loads((self.reuse_stage_a/"manifest.json").read_text())
            if self.previous["data"] != self.manifest["data"] or self.previous["config"]["features"] != self.manifest["config"]["features"]:
                raise ValueError("Stage A feature reuse requires identical data and preprocessing")
            for name, sha in self.previous["source"].items():
                if hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest() != sha:
                    raise ValueError(f"Stage A source changed: {name}")
        write_json(self.output/"protocol.json", {
            "backbones": [asdict(c) for c in backbones()], "item_scales": [0., .5, 1.],
            "interaction_penalties": [.01, .1, 1.], "gate": GATE_THRESHOLDS,
            "selection": "66 additive candidates, then gated 3 interaction alternatives",
        })

    def _feature_key(self, ids):
        return digest({"kind": "refined-features", **self.provenance(ids),
                       "features": asdict(self.config.features)})

    def features(self, ids, candidate=None):
        key = self._feature_key(ids)
        if key != self._features_key:
            path = self.output/"cache/features"/f"{key}.joblib"
            if path.exists():
                value = joblib.load(path)
            else:
                self.progress(f"Prepare refined feature partition: {ids}")
                data = self.subset(ids)
                features = RefinedFeatures(self.config.features)
                reused = None
                if self.previous:
                    kind = TrustCandidate(metadata=True, l2=.001, multiplier=1.)
                    old_key = digest({
                        "kind": "features", "source": digest(self.previous["source"]),
                        "training_data": {b: self.fingerprints[b] for b in sorted(ids)},
                        "backbone": kind.backbone(), "features": self.previous["config"]["features"],
                    })
                    previous_path = self.reuse_stage_a/"cache/features"/f"{old_key}.joblib"
                    if previous_path.exists():
                        reused = joblib.load(previous_path)
                _, weights = training_targets(data)
                encoded = features.fit_transform(data.inputs.to_dict("records"), weights, reused=reused)
                value = features, encoded
                dump(path, value)
                write_json(path.with_suffix(".json"), {
                    "training_ids": ids, "reused_stage_a": reused is not None,
                    "columns": {g: len(v) for g, v in features.columns.items()},
                    "dimensions": {g: b.matrix.shape[1] for g, b in encoded.items()},
                })
            self._features_key, self._features_value = key, value
        return self._features_value

    def model(self, ids, candidate):
        ids = self.training_ids(ids, candidate)
        base = replace(candidate, item_scale=1.)
        path = self.output/"cache/models"/f"{self.key(ids, base, 'model')}.joblib"
        if path.exists():
            model = joblib.load(path)
        else:
            start = perf_counter()
            self.progress(f"Fit refinement: {ids} {arm_name(base)} interaction={base.interaction_penalty}")
            features, encoded = self.features(ids)
            penalties = [(g, base.multiplier) for g in PARENTS["subject_identity"]]
            if base.interaction_penalty:
                penalties.append((INTERACTION, base.interaction_penalty))
            config = RaschConfig(l2=base.l2, group_penalties=tuple(penalties),
                                 prior_sd=base.prior_sd, adaptation_method=base.adaptation)
            model = RefinedRaschModel(groups=base.groups(), config=config, feature_config=self.config.features)
            training = self.subset(ids)
            model.fit_encoded(training, features, encoded)
            if not model.fit_diagnostics_["converged"]:
                model.config = replace(config, max_iter=1200)
                model.fit_encoded(training, features, encoded)
            if not model.fit_diagnostics_["converged"]:
                raise RuntimeError("Refined fit failed to converge")
            _, weights = training_targets(training)
            difficulty = np.zeros(len(weights))
            for group in model.groups:
                if group.startswith("item_"):
                    block = encoded[group]
                    difficulty += np.asarray(block.matrix @ model.coef_[group]).ravel()[block.row_indices]
            model.mean_difficulty_ = float(weights @ difficulty)
            model.study_training_ids_ = ids
            dump(path, model)
            write_json(path.with_suffix(".json"), {
                "training_ids": ids, "candidate": asdict(base), "fit": model.fit_diagnostics_,
                "training_mean_difficulty": model.mean_difficulty_, "seconds": perf_counter()-start,
                **self.provenance(ids),
            })
        return scaled_model(model, candidate.item_scale, model.mean_difficulty_)

    def logits(self, ids, candidate, heldout):
        ids = self.training_ids(ids, candidate)
        if heldout in ids:
            raise ValueError("Heldout domain leaked into refined fitting")
        key = digest({"model": self.key(ids, candidate, "model"), "evaluation": self.fingerprints[heldout]})
        if key not in self._logits:
            path = self.output/"cache/logits"/f"{key}.joblib"
            if path.exists():
                value = joblib.load(path)
            else:
                model = self.model(ids, candidate)
                encoding_key = digest({"features": self._feature_key(ids), "evaluation": self.fingerprints[heldout]})
                if encoding_key not in self._encoded_cache:
                    ep = self.output/"cache/evaluation_features"/f"{encoding_key}.joblib"
                    if ep.exists():
                        encoded = joblib.load(ep)
                    else:
                        encoded = model.features.transform(self.subset([heldout]).inputs.to_dict("records"))
                        dump(ep, encoded)
                    self._encoded_cache[encoding_key] = encoded
                    if len(self._encoded_cache) > 1:
                        self._encoded_cache.popitem(last=False)
                value = model.logits_encoded(self._encoded_cache[encoding_key], len(self.subset([heldout]).inputs))
                dump(path, value)
            if len(self._logits) >= 128:
                self._logits.pop(next(iter(self._logits)))
            self._logits[key] = value
        return self._logits[key]

    def interaction_gate(self, parent_ids):
        parent_ids = tuple(sorted(parent_ids))
        folder = self.output/"gates"/digest(self.provenance(parent_ids))
        if (folder/"gate.json").exists():
            return json.loads((folder/"gate.json").read_text())
        folder.mkdir(parents=True, exist_ok=True)
        folds = []
        for benchmark in parent_ids:
            training = tuple(b for b in parent_ids if b != benchmark)
            logits = self.logits(training, RefinedCandidate(), benchmark)
            contrasts = matched_residual_contrasts(self.subset([benchmark]).inputs, logits)
            contrasts.to_parquet(folder/f"{benchmark}_contrasts.parquet", index=False)
            folds.append({"heldout": benchmark, "training_ids": training,
                          "descriptors": summarize_gate(contrasts)})
        result = {"parent_ids": parent_ids, "thresholds": GATE_THRESHOLDS, "folds": folds,
                  "opened": any(d["opens_gate"] for f in folds for d in f["descriptors"]),
                  "interpretation": "Exploratory replication gate; overlapping subject pairs are dependent"}
        write_json(folder/"gate.json", result)
        return result

    def select_refined(self, parent_ids):
        parent_ids = self.training_ids(parent_ids, RefinedCandidate())
        folder = self.output/"selections"/digest(self.provenance(parent_ids))
        path = folder/"refinement.json"
        if path.exists():
            return json.loads(path.read_text())
        additive_path = folder/"additive.json"
        if additive_path.exists():
            additive = json.loads(additive_path.read_text())
        else:
            scores = [self.score(parent_ids, replace(c, item_scale=k))
                      for c in backbones() for k in (0., .5, 1.)]
            additive = {"candidates": scores, "selected": choose_refined(scores, self.config.tie_tolerance)}
            write_json(additive_path, additive)
        gate = self.interaction_gate(parent_ids)
        trials = [additive["selected"]]
        if gate["opened"]:
            base = RefinedCandidate.from_dict(additive["selected"]["candidate"])
            trials += [self.score(parent_ids, replace(base, interaction_penalty=p)) for p in (.01, .1, 1.)]
        result = {"parent_ids": parent_ids, "additive": additive, "gate": gate,
                  "interaction_candidates": trials,
                  "selected": choose_refined(trials, self.config.tie_tolerance)}
        write_json(path, result)
        return result

    def run_refinement(self):
        for benchmark in self.categorical:
            training = tuple(b for b in self.categorical if b != benchmark)
            self.progress(f"Select refinement; outer={benchmark}")
            selection = self.select_refined(training)
            for name, chosen in (("selected_additive", selection["additive"]["selected"]),
                                 ("selected_gated", selection["selected"])):
                result = self.evaluate(training, RefinedCandidate.from_dict(chosen["candidate"]), benchmark,
                                       export=name, predictions=True)
                self.progress(f"{benchmark} {name}: ALC={result['alc']:.6f}")
            for candidate in backbones():
                self.evaluate(training, candidate, benchmark, export=arm_name(candidate))
            self.report()
        selection = self.select_refined(self.categorical)
        candidate = RefinedCandidate.from_dict(selection["selected"]["candidate"])
        model = self.model(self.categorical, candidate)
        dump(self.output/"final_model.joblib", model)
        write_json(self.output/"final_model_manifest.json", {
            "selection": selection["selected"], "gate_opened": selection["gate"]["opened"],
            "scope": "All-public development fit; selection score is not outer performance",
            "artifact_sha256": hashlib.sha256((self.output/"final_model.joblib").read_bytes()).hexdigest(),
            **self.manifest,
        })
