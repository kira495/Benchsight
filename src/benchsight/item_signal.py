"""Grouped item generalization diagnostics with independent item regularization.

No changes to the historical predictor, encoders, or studies. Every split keeps
all responses for a canonical input, so existing mean/count/variance are exact.
"""
from dataclasses import asdict, dataclass
import hashlib
import itertools
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit

from .calibration import adapted_probabilities
from .data import CanonicalDataset
from .diagnostics import prediction_metrics
from .features import FeatureConfig, RaschFeatures, clean
from .metrics import BUDGETS, brier_alc
from .rasch import FeatureRaschModel, RaschConfig, training_targets
from .rasch_study import digest, dump, write_json
from .simulator import build_protocols


GROUPS = ("subject_identity", "subject_config", "subject_time", "item_structure", "item_semantic")


@dataclass(frozen=True)
class SignalConfig:
    item_penalties: tuple[float, ...] = (.0001, .001, .01, .1, 1.)
    subject_penalty: float = .1
    folds: int = 5
    split_seed: int = 20260923
    acquisition_seeds: tuple[int, ...] = (0, 1, 2)
    min_items: int = 80
    tie_tolerance: float = .0001

    def __post_init__(self):
        if (not self.item_penalties or len(set(self.item_penalties)) != len(self.item_penalties)
                or any(not np.isfinite(x) or x <= 0 for x in (*self.item_penalties, self.subject_penalty))):
            raise ValueError("Penalties must be distinct, finite and positive")
        if self.folds < 2 or self.min_items < 2 or not self.acquisition_seeds:
            raise ValueError("Invalid fold or acquisition configuration")
        if len(set(self.acquisition_seeds)) != len(self.acquisition_seeds) or self.tie_tolerance < 0:
            raise ValueError("Invalid seeds or tolerance")


def item_groups(inputs):
    """Union same source item and same nonempty text, independent of outcomes."""
    parent = {}

    def root(key):
        parent.setdefault(key, key)
        if parent[key] != key:
            parent[key] = root(parent[key])
        return parent[key]

    nodes = []
    for row in inputs.to_dict("records"):
        item = digest([row.get("collection", row["benchmark_id"]), row["item_id"]])
        text = clean(row.get("item_content"))
        node = "id:" + item
        nodes.append(node)
        root(node)
        if text:
            content = "text:" + hashlib.sha256(text.encode()).hexdigest()
            a, b = sorted((root(node), root(content)))
            parent[b] = a
    return np.asarray([root(node) for node in nodes])


def subset(data, indices):
    inputs = data.inputs.iloc[np.asarray(indices, dtype=int)].reset_index(drop=True)
    responses = data.responses[data.responses.input_id.isin(inputs.input_id)].reset_index(drop=True)
    benchmarks = data.benchmarks[data.benchmarks.benchmark_id.isin(inputs.benchmark_id)].reset_index(drop=True)
    return CanonicalDataset(inputs, responses, benchmarks, data.stats)


def penalty_config(item_penalty, subject_penalty=.1):
    groups = (("subject_identity", 10.),)
    if item_penalty is not None:
        groups += tuple((g, item_penalty / subject_penalty) for g in GROUPS if g.startswith("item_"))
    return RaschConfig(l2=subject_penalty, group_penalties=groups, max_iter=1200)


def arm_name(penalty):
    return "subject_only" if penalty is None else f"item_l2_{penalty:g}"


def static_metrics(frame, logits):
    rows = []
    frame = frame.reset_index(drop=True)
    for (benchmark, subject), group in frame.groupby(["benchmark_id", "subject_id"], sort=True):
        z = np.asarray(logits)[group.index]
        n, y, v = (group[f"response_{c}"].to_numpy(float) for c in ("count", "mean", "variance"))
        metrics = prediction_metrics(expit(z), y, v, n, diagnostics=True)
        # Use observed endpoints, not moment closeness, to certify binary labels.
        binary = bool(group.response_min.isin([0., 1.]).all() and group.response_max.isin([0., 1.]).all()
                      and np.allclose(v, y * (1-y), rtol=0, atol=1e-12))
        if not binary:
            metrics.update(auc=np.nan, auc_defined=False)
        rows.append({"benchmark_id": benchmark, "subject_id": subject,
                     "inputs": len(group), "items": group.item_id.nunique(), "responses": int(n.sum()),
                     "soft_ce": float(n @ (np.logaddexp(0, z) - y*z) / n.sum()),
                     "repeat_variance": float(n @ v / n.sum()), "binary_outcomes": binary, **metrics})
    return pd.DataFrame(rows)


def choose_penalty(scores, tolerance):
    if not scores or any(not np.isfinite(row["alc"]) for row in scores):
        raise ValueError("Complete finite inner scores required")
    best = min(row["alc"] for row in scores)
    return max((r for r in scores if r["alc"] <= best+tolerance), key=lambda r: r["item_penalty"])


class ItemSignalStudy:
    def __init__(self, data, output, features=FeatureConfig(), config=SignalConfig(), *, resume=False, progress=print):
        categorical = set(data.benchmarks.loc[data.benchmarks.categorical, "benchmark_id"])
        self.data = subset(data, np.flatnonzero(data.inputs.benchmark_id.isin(categorical)))
        self.output, self.features, self.config, self.progress = Path(output), features, config, progress
        self.domains = self.data.benchmark_ids
        if len(self.domains) < 3:
            raise ValueError("At least three categorical domains needed")
        self.groups = item_groups(self.data.inputs)
        self.fold = np.array([int(digest([config.split_seed, g])[:16], 16) % config.folds for g in self.groups])
        self._features_cache = None
        self._protocol_cache = {}
        source = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(__file__).parent.glob("*.py"))}
        data_hash = hashlib.sha256()
        for frame in (self.data.inputs, self.data.responses, self.data.benchmarks):
            data_hash.update(pd.util.hash_pandas_object(frame, index=False).values.tobytes())
        self.manifest = {"schema": 1, "source": source, "data_sha256": data_hash.hexdigest(),
                         "revision": data.stats.get("revision"), "features": asdict(features), "config": asdict(config),
                         "versions": {m.__name__: m.__version__ for m in (np, pd, joblib)}}
        path = self.output / "manifest.json"
        if path.exists():
            if not resume or digest(json.loads(path.read_text())) != digest(self.manifest):
                raise ValueError("Existing study requires --resume and identical provenance")
        else:
            write_json(path, self.manifest)
        assignments = self.data.inputs[["input_id", "benchmark_id", "subject_id", "item_id"]].copy()
        assignments["item_group"], assignments["fold"] = self.groups, self.fold
        assignments.to_parquet(self.output / "assignments.parquet", index=False)

    def domain_split(self, excluded, evaluation):
        benchmark = self.data.inputs.benchmark_id
        blocked = benchmark.isin(excluded).to_numpy()
        purge = np.isin(self.groups, np.unique(self.groups[blocked]))
        return np.flatnonzero(~blocked & ~purge), np.flatnonzero(benchmark.eq(evaluation))

    def within_split(self, fold):
        return np.flatnonzero(self.fold != fold), np.flatnonzero(self.fold == fold)

    def check_split(self, train, test):
        if not len(train) or not len(test):
            raise ValueError("Empty training/evaluation split")
        if set(self.groups[train]) & set(self.groups[test]):
            raise ValueError("Item group leakage")

    def fit(self, train, penalty):
        training = subset(self.data, train)
        key = digest(training.inputs.input_id.tolist())
        path = self.output / "fits" / key / f"{arm_name(penalty)}.joblib"
        if path.exists():
            return joblib.load(path), key
        if self._features_cache is None or self._features_cache[0] != key:
            feature_path = self.output / "features" / f"{key}.joblib"
            if feature_path.exists():
                fitted_features, encoded = joblib.load(feature_path)
            else:
                fitted_features = RaschFeatures(GROUPS, self.features)
                encoded = fitted_features.fit_transform(training.inputs.to_dict("records"))
                dump(feature_path, (fitted_features, encoded))
            self._features_cache = (key, fitted_features, encoded)
        _, fitted_features, encoded = self._features_cache
        groups = tuple(g for g in GROUPS if penalty is not None or g.startswith("subject_"))
        model = FeatureRaschModel(groups=groups, feature_config=self.features,
                                  config=penalty_config(penalty, self.config.subject_penalty))
        model.fit_encoded(training, fitted_features, encoded)
        if not model.fit_diagnostics_["converged"]:
            raise RuntimeError(f"Nonconverged fit: {key}, {penalty}")
        _, weights = training_targets(training)
        difficulty = np.zeros(len(train))
        for group in groups:
            if group.startswith("item_"):
                block = encoded[group]
                difficulty += np.asarray(block.matrix @ model.coef_[group]).ravel()[block.row_indices]
        model.signal_mean_difficulty_ = float(weights @ difficulty)
        model.signal_training_inputs_ = training.inputs.input_id.tolist()
        dump(path, model)
        write_json(path.with_suffix(".json"), {"item_penalty": penalty, "training_key": key,
                   "training_domains": training.benchmark_ids, "fit": model.fit_diagnostics_,
                   "training_inputs_sha256": digest(model.signal_training_inputs_),
                   "model_sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        return model, key

    def protocols(self, indices):
        key = digest(self.data.inputs.iloc[indices].input_id.tolist())
        if key not in self._protocol_cache:
            data = subset(self.data, indices)
            lookup = {v: i for i, v in enumerate(data.inputs.input_id)}
            prepared = []
            for seed in self.config.acquisition_seeds:
                for p in build_protocols(data, seed=seed, min_items=self.config.min_items):
                    prepared.append((p, np.array([lookup[r["input_id"]] for r in p.evaluation_inputs]),
                                     np.array([lookup[a.input["input_id"]] for a in p.acquisition_labels], dtype=int)))
            self._protocol_cache[key] = prepared
        return self._protocol_cache[key]

    def acquisition(self, indices, logits, variant):
        frame = self.data.inputs.iloc[indices].reset_index(drop=True)
        rows = []
        for p, query, labels in self.protocols(indices):
            outcomes = np.array([a.outcome for a in p.acquisition_labels])
            evaluation = frame.iloc[query]
            for budget in BUDGETS:
                probability = adapted_probabilities(logits[query], logits[labels[:budget]], outcomes[:budget], 1., "map")
                metrics = prediction_metrics(probability, evaluation.response_mean, evaluation.response_variance,
                                             evaluation.response_count, diagnostics=True)
                rows.append({"benchmark_id": p.benchmark_id, "subject_id": p.subject_id, "seed": p.seed,
                             "budget": budget, "variant": variant, "labels_acquired": min(budget, len(labels)), **metrics})
        return pd.DataFrame(rows)

    def evaluate(self, name, train, test, penalty, *, acquisition=False, training_metrics=True):
        self.check_split(train, test)
        destination = self.output / "evaluations" / name / arm_name(penalty)
        if (destination / "complete.json").exists():
            return destination
        self.progress(f"{name}: {arm_name(penalty)} ({len(train)} train, {len(test)} held-out inputs)")
        model, key = self.fit(train, penalty)
        destination.mkdir(parents=True, exist_ok=True)
        metrics, curves = [], []
        parts = (("train", train), ("test", test)) if training_metrics else (("test", test),)
        for partition, indices in parts:
            frame = self.data.inputs.iloc[indices].reset_index(drop=True)
            encoded = model.features.transform(frame.to_dict("records"), groups=model.groups)
            z = model.logits_encoded(encoded, len(frame))
            flat = np.full(len(frame), model.intercept_ - model.signal_mean_difficulty_)
            for group in model.groups:
                if group.startswith("subject_"):
                    block = encoded[group]
                    flat += np.asarray(block.matrix @ model.coef_[group]).ravel()[block.row_indices]
            predictions = frame[["input_id"]].copy()
            predictions["logit"], predictions["centered_flat_logit"] = z, flat
            predictions.to_parquet(destination / f"{partition}_predictions.parquet", index=False)
            for variant, values in (("full", z), ("centered_flat", flat)):
                result = static_metrics(frame, values)
                result["partition"], result["variant"] = partition, variant
                metrics.append(result)
                if acquisition and partition == "test":
                    curves.append(self.acquisition(test, values, variant))
        pd.concat(metrics, ignore_index=True).to_parquet(destination / "static.parquet", index=False)
        if acquisition:
            budgets = pd.concat(curves, ignore_index=True)
            if budgets.empty:
                raise ValueError(f"No eligible acquisition pairs: {name}")
            budgets.to_parquet(destination / "budgets.parquet", index=False)
            pair_rows = []
            for identity, group in budgets.groupby(["benchmark_id", "subject_id", "seed", "variant"]):
                pair_rows.append(dict(zip(["benchmark_id", "subject_id", "seed", "variant"], identity),
                                      alc=brier_alc(dict(zip(group.budget, group.brier)))))
            pd.DataFrame(pair_rows).to_parquet(destination / "pairs.parquet", index=False)
        write_json(destination / "complete.json", {"training_key": key, "item_penalty": penalty,
                   "test_inputs_sha256": digest(self.data.inputs.iloc[test].input_id.tolist()),
                   "training_metrics": training_metrics, "acquisition": acquisition})
        return destination

    def select(self, outer):
        scores = []
        for penalty in self.config.item_penalties:
            parts = []
            for inner in self.domains:
                if inner == outer:
                    continue
                train, test = self.domain_split((outer, inner), inner)
                path = self.evaluate(f"inner/{outer}/{inner}", train, test, penalty,
                                     acquisition=True, training_metrics=False)
                pairs = pd.read_parquet(path / "pairs.parquet")
                parts.append(pairs[pairs.variant.eq("full")])
            values = pd.concat(parts, ignore_index=True)
            scores.append({"item_penalty": penalty, "alc": float(values.alc.mean()),
                           "curves": len(values), "domains": sorted(values.benchmark_id.unique())})
        selected = choose_penalty(scores, self.config.tie_tolerance)
        result = {"outer": outer, "scores": scores, "selected": selected}
        write_json(self.output / "selections" / f"{outer}.json", result)
        return result

    def run(self):
        # Complete inner selection before the associated outer outcomes are scored.
        for outer in self.domains:
            selection = self.select(outer)
            self.progress(f"Locked {outer}: item penalty {selection['selected']['item_penalty']:g}")
            train, test = self.domain_split((outer,), outer)
            for penalty in (*self.config.item_penalties, None):
                self.evaluate(f"outer/{outer}", train, test, penalty, acquisition=True)
        for fold in range(self.config.folds):
            train, test = self.within_split(fold)
            for penalty in (*self.config.item_penalties, None):
                self.evaluate(f"within/{fold}", train, test, penalty)
        self.report()

    def report(self):
        static, budgets, pairs, matched = [], [], [], []
        for regime in ("outer", "within"):
            folds = self.domains if regime == "outer" else range(self.config.folds)
            for fold, penalty in itertools.product(folds, (*self.config.item_penalties, None)):
                path = self.output / "evaluations" / regime / str(fold) / arm_name(penalty)
                frame = pd.read_parquet(path / "static.parquet")
                frame["regime"], frame["fold"], frame["arm"] = regime, str(fold), arm_name(penalty)
                static.append(frame)
                if regime == "outer":
                    for filename, target in (("budgets", budgets), ("pairs", pairs)):
                        frame = pd.read_parquet(path / f"{filename}.parquet")
                        frame["arm"] = arm_name(penalty)
                        target.append(frame)
                else:
                    within = pd.read_parquet(path / "test_predictions.parquet").set_index("input_id")
                    out = pd.concat([pd.read_parquet(self.output / "evaluations/outer" / d / arm_name(penalty)
                                                    / "test_predictions.parquet") for d in self.domains]).set_index("input_id")
                    inputs = self.data.inputs.set_index("input_id").loc[within.index].reset_index()
                    for source, predictions in (("familiar_domain", within), ("unseen_domain", out.loc[within.index])):
                        row = static_metrics(inputs, predictions.logit.to_numpy())
                        row["regime"], row["fold"], row["arm"] = source, str(fold), arm_name(penalty)
                        matched.append(row)
        static = pd.concat(static, ignore_index=True)
        static.to_parquet(self.output / "static_metrics.parquet", index=False)
        matched = pd.concat(matched, ignore_index=True)
        matched.to_parquet(self.output / "matched_items.parquet", index=False)
        budgets, pairs = pd.concat(budgets, ignore_index=True), pd.concat(pairs, ignore_index=True)
        selected = {d: arm_name(json.loads((self.output / "selections" / f"{d}.json").read_text())["selected"]["item_penalty"])
                    for d in self.domains}
        for name, frame in (("budgets", budgets), ("pairs", pairs)):
            chosen = frame[frame.apply(lambda r: r.arm == selected[r.benchmark_id], axis=1) & frame.variant.eq("full")].copy()
            chosen["arm"] = "nested_selected"
            frame = pd.concat([frame, chosen], ignore_index=True)
            frame.to_parquet(self.output / f"outer_{name}.parquet", index=False)
        columns = ["brier", "item_gain", "auc", "prediction_variance", "prediction_outcome_covariance", "soft_ce", "repeat_variance"]
        # Average fold repetitions within a pair first, then pairs. Also expose domains.
        for filename, frame, keys in (("static_summary", static, ["regime", "partition", "variant", "arm"]),
                                      ("matched_summary", matched, ["regime", "arm"])):
            per_pair = frame.groupby([*keys, "benchmark_id", "subject_id"], dropna=False)[columns].mean()
            per_pair.groupby(keys + ["benchmark_id"])[columns].mean().to_csv(self.output / f"{filename}_by_domain.csv")
            per_pair.groupby(keys)[columns].mean().to_csv(self.output / f"{filename}.csv")
