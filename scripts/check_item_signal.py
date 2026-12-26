#!/usr/bin/env python3
"""Independently audit split, fit, selection, response scores and runtime evidence."""
import argparse
from dataclasses import replace
import hashlib
import itertools
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

from benchsight.data import ITEM_FIELDS, SUBJECT_FIELDS, load_measurement_db
from benchsight.features import FeatureConfig
from benchsight.item_signal import GROUPS, ItemSignalStudy, SignalConfig, arm_name, subset
from benchsight.metrics import BUDGETS, brier_alc
from benchsight.rasch import pair_offset
from benchsight.rasch_study import digest, write_json
from benchsight.semantic import SemanticConfig


def audit(study):
    output, config = study.output, study.config
    max_brier_error = max_runtime_error = max_logit_error = 0.
    checked_fits, evaluations, public_checks, score_checks = {}, 0, 0, 0
    # Reconstruct aggregates from original response rows, not saved prediction summaries.
    raw = study.data.responses.groupby("input_id").response
    moments = raw.agg(["mean", "count", "min", "max"])
    moments["variance"] = raw.var(ddof=0)
    for column in moments:
        actual = study.data.inputs.set_index("input_id")[f"response_{column}"]
        assert np.allclose(actual, moments.loc[actual.index, column], rtol=0, atol=1e-12), column
    assignments = pd.read_parquet(output / "assignments.parquet")
    assert assignments.input_id.tolist() == study.data.inputs.input_id.tolist()
    assert np.array_equal(assignments.item_group, study.groups)
    assert np.array_equal(assignments.fold, study.fold)
    cases = []
    for outer in study.domains:
        for inner in study.domains:
            if inner != outer:
                cases.append((f"inner/{outer}/{inner}", *study.domain_split((outer, inner), inner),
                              config.item_penalties, False, True))
        cases.append((f"outer/{outer}", *study.domain_split((outer,), outer),
                      (*config.item_penalties, None), True, True))
    for fold in range(config.folds):
        cases.append((f"within/{fold}", *study.within_split(fold), (*config.item_penalties, None), True, False))
    for name, train, test, penalties, training_metrics, acquisition in cases:
        study.check_split(train, test)
        training_ids = study.data.inputs.iloc[train].input_id.tolist()
        key = digest(training_ids)
        for penalty in penalties:
            path = output / "evaluations" / name / arm_name(penalty)
            assert (path / "complete.json").exists(), f"Missing evaluation: {path}"
            info = json.loads((path / "complete.json").read_text())
            assert info == {"training_key": key, "item_penalty": penalty, "training_metrics": training_metrics,
                            "acquisition": acquisition, "test_inputs_sha256": digest(study.data.inputs.iloc[test].input_id.tolist())}
            model_path = output / "fits" / key / f"{arm_name(penalty)}.joblib"
            model = joblib.load(model_path)
            assert model.signal_training_inputs_ == training_ids
            assert model.fit_diagnostics_["converged"]
            assert model.config.l2 == config.subject_penalty
            expected = {"subject_identity": 10.}
            if penalty is not None:
                expected.update({g: penalty / config.subject_penalty for g in GROUPS if g.startswith("item_")})
            assert dict(model.config.group_penalties) == expected
            assert model.groups == tuple(g for g in GROUPS if penalty is not None or g.startswith("subject_"))
            fit_info = json.loads(model_path.with_suffix(".json").read_text())
            model_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()
            assert model_hash == fit_info["model_sha256"]
            checked_fits[str(model_path.relative_to(output))] = model_hash
            static = pd.read_parquet(path / "static.parquet")
            for partition, indices in ((("train", train), ("test", test)) if training_metrics else (("test", test),)):
                prediction = pd.read_parquet(path / f"{partition}_predictions.parquet")
                frame = study.data.inputs.iloc[indices].reset_index(drop=True)
                assert prediction.input_id.tolist() == frame.input_id.tolist()
                stats = moments.loc[frame.input_id]
                assert np.isfinite(prediction[["logit", "centered_flat_logit"]]).all().all()
                for variant, column in (("full", "logit"), ("centered_flat", "centered_flat_logit")):
                    probabilities = expit(prediction[column].to_numpy())
                    losses = stats["variance"].to_numpy() + (stats["mean"].to_numpy() - probabilities)**2
                    for (benchmark, subject), group in frame.groupby(["benchmark_id", "subject_id"]):
                        loc = group.index.to_numpy()
                        counts = stats["count"].to_numpy()[loc]
                        expected_brier = float(np.average(losses[loc], weights=counts))
                        stored = static[(static.partition == partition) & (static.variant == variant)
                                        & (static.benchmark_id == benchmark) & (static.subject_id == subject)]
                        assert len(stored) == 1
                        row = stored.iloc[0]
                        error = abs(expected_brier - row.brier)
                        max_brier_error = max(max_brier_error, error)
                        assert error < 1e-12
                        mean_p = np.average(probabilities[loc], weights=counts)
                        expected_flat = np.average(stats["variance"].to_numpy()[loc] +
                                                   (stats["mean"].to_numpy()[loc]-mean_p)**2, weights=counts)
                        assert abs((expected_flat-expected_brier)-row.item_gain) < 1e-12
                        assert abs(row.decomposition_brier-row.brier) < 1e-12
                        score_checks += 1
                # Test real inference from visible fields, not encoded evaluation matrices.
                sample = np.unique(np.linspace(0, len(frame)-1, min(3, len(frame)), dtype=int))
                actual_z = model.base_logits(frame.iloc[sample].to_dict("records"))
                error = float(np.max(np.abs(actual_z - prediction.logit.to_numpy()[sample])))
                max_logit_error = max(max_logit_error, error)
                assert error < 1e-10
                if partition == "test" and acquisition:
                    budgets = pd.read_parquet(path / "budgets.parquet")
                    stored_pairs = pd.read_parquet(path / "pairs.parquet")
                    assert len(budgets) == len(study.protocols(test))*len(BUDGETS)*2
                    assert len(stored_pairs) == len(study.protocols(test))*2
                    for protocol_index, (p, query, labels) in enumerate(study.protocols(test)):
                        outcome = np.array([a.outcome for a in p.acquisition_labels])
                        for variant, column in (("full", "logit"), ("centered_flat", "centered_flat_logit")):
                            z = prediction[column].to_numpy()
                            scores = {}
                            for budget in BUDGETS:
                                delta = pair_offset(z[labels[:budget]], outcome[:budget], 1.)
                                prob = expit(z[query]+delta)
                                n = stats["count"].to_numpy()[query]
                                loss = stats["variance"].to_numpy()[query]+(stats["mean"].to_numpy()[query]-prob)**2
                                score = float(np.average(loss, weights=n))
                                record = budgets[(budgets.benchmark_id == p.benchmark_id) & (budgets.subject_id == p.subject_id)
                                                 & (budgets.seed == p.seed) & (budgets.budget == budget) & (budgets.variant == variant)]
                                assert len(record) == 1
                                error = abs(score-record.iloc[0].brier)
                                max_brier_error = max(max_brier_error, error)
                                assert error < 1e-12
                                scores[budget] = score
                                score_checks += 1
                                if protocol_index == 0 and variant == "full" and budget in (0, 1, 31):
                                    def public(row):
                                        return [{f: row.get(f, "") for f in SUBJECT_FIELDS},
                                                {f: row.get(f, "") for f in ITEM_FIELDS}]
                                    target = p.evaluation_inputs[0]
                                    supplied = [[public(a.input), a.outcome] for a in p.acquisition_labels[:budget]]
                                    value = model.predict_input(public(target), supplied)
                                    error = abs(value-prob[0])
                                    max_runtime_error = max(max_runtime_error, error)
                                    assert error < 1e-10
                                    public_checks += 1
                            row = stored_pairs[(stored_pairs.benchmark_id == p.benchmark_id) & (stored_pairs.subject_id == p.subject_id)
                                               & (stored_pairs.seed == p.seed) & (stored_pairs.variant == variant)]
                            assert len(row) == 1 and abs(row.iloc[0].alc-brier_alc(scores)) < 1e-12
            evaluations += 1
    assert len(list((output / "selections").glob("*.json"))) == len(study.domains)
    selected_arms = {}
    for outer in study.domains:
        selection = json.loads((output / "selections" / f"{outer}.json").read_text())
        scores = []
        for penalty in config.item_penalties:
            frames = [pd.read_parquet(output / "evaluations/inner" / outer / inner / arm_name(penalty) / "pairs.parquet")
                      for inner in study.domains if inner != outer]
            pairs = pd.concat(frames)
            score = float(pairs.loc[pairs.variant.eq("full"), "alc"].mean())
            stored = [s for s in selection["scores"] if s["item_penalty"] == penalty]
            assert len(stored) == 1 and abs(stored[0]["alc"]-score) < 1e-12
            assert set(stored[0]["domains"]) == set(study.domains)-{outer}
            scores.append((penalty, score))
        best = min(score for _, score in scores)
        chosen = max(penalty for penalty, score in scores if score <= best+config.tie_tolerance)
        assert selection["selected"]["item_penalty"] == chosen
        selected_arms[outer] = arm_name(chosen)
    outer_pairs = pd.read_parquet(output / "outer_pairs.parquet")
    for domain, arm in selected_arms.items():
        original = outer_pairs[(outer_pairs.benchmark_id == domain) & (outer_pairs.arm == arm) & outer_pairs.variant.eq("full")]
        selected = outer_pairs[(outer_pairs.benchmark_id == domain) & outer_pairs.arm.eq("nested_selected")]
        assert len(original) == len(selected) > 0
        assert np.array_equal(original.alc.to_numpy(), selected.alc.to_numpy())
    matched = pd.read_parquet(output / "matched_items.parquet")
    for fold, penalty in itertools.product(range(config.folds), (*config.item_penalties, None)):
        _, indices = study.within_split(fold)
        inputs = study.data.inputs.iloc[indices].reset_index(drop=True)
        within = pd.read_parquet(output / "evaluations/within" / str(fold) / arm_name(penalty) / "test_predictions.parquet").set_index("input_id")
        out = pd.concat([pd.read_parquet(output / "evaluations/outer" / d / arm_name(penalty) / "test_predictions.parquet")
                         for d in study.domains]).set_index("input_id")
        for regime, predictions in (("familiar_domain", within), ("unseen_domain", out)):
            for (domain, subject), group in inputs.groupby(["benchmark_id", "subject_id"]):
                stats = moments.loc[group.input_id]
                p = expit(predictions.loc[group.input_id].logit.to_numpy())
                expected = np.average(stats["variance"]+(stats["mean"]-p)**2, weights=stats["count"])
                row = matched[(matched.regime == regime) & (matched.fold == str(fold)) & (matched.arm == arm_name(penalty))
                              & (matched.benchmark_id == domain) & (matched.subject_id == subject)]
                assert len(row) == 1 and abs(expected-row.iloc[0].brier) < 1e-12
    return {"complete": True, "evaluations": evaluations, "unique_fits": len(checked_fits),
            "score_checks": score_checks, "public_api_comparisons": public_checks,
            "max_brier_error": max_brier_error, "max_logit_error": max_logit_error,
            "max_runtime_error": max_runtime_error, "selected_arms": selected_arms,
            "model_hashes": checked_fits}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts/results/item-signal-c")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/measurement-db")
    args = parser.parse_args()
    manifest = json.loads((args.output_dir / "manifest.json").read_text())
    cfg = dict(manifest["config"])
    for key in ("item_penalties", "acquisition_seeds"):
        cfg[key] = tuple(cfg[key])
    features = dict(manifest["features"])
    features["semantic"] = SemanticConfig(**features["semantic"])
    with threadpool_limits(limits=1):
        study = ItemSignalStudy(load_measurement_db(args.data_root), args.output_dir, FeatureConfig(**features),
                                SignalConfig(**cfg), resume=True, progress=lambda _: None)
        result = audit(study)
    # Additional real-workspace regression evidence; old artifacts are read only.
    preserved = {}
    for directory, artifact, metadata in (
        ("rasch-v2", "final_model.joblib", "final_model_manifest.json"),
        ("feature-trust-a", "stage_a_model.joblib", "stage_a_model_manifest.json"),
        ("feature-refinement-b", "final_model.joblib", "final_model_manifest.json"),
    ):
        root = ROOT / "artifacts/results" / directory
        if not (root / metadata).exists():
            continue
        prior = json.loads((root / "manifest.json").read_text())
        for filename, expected in prior["source"].items():
            assert hashlib.sha256((ROOT / "src/benchsight" / filename).read_bytes()).hexdigest() == expected
        actual = hashlib.sha256((root / artifact).read_bytes()).hexdigest()
        assert actual == json.loads((root / metadata).read_text())["artifact_sha256"]
        preserved[directory] = {"sources_unchanged": True, "artifact_sha256": actual}
    result["historical_preservation"] = preserved
    anchor_errors = {}
    for domain in study.domains:
        old = ROOT / "artifacts/results/feature-trust-a/evaluations/fixed_full_k1" / domain / "pairs.parquet"
        current = args.output_dir / "evaluations/outer" / domain / "item_l2_0.1/pairs.parquet"
        if old.exists() and current.exists():
            a, b = pd.read_parquet(current), pd.read_parquet(old)
            keys = ["benchmark_id", "subject_id", "seed"]
            a = a[a.variant.eq("full")].set_index(keys).alc.sort_index()
            b = b.set_index(keys).brier_alc.sort_index()
            assert a.index.equals(b.index)
            error = float((a-b).abs().max())
            assert error < 1e-12, "Anchor mismatch; investigate before comparison"
            anchor_errors[domain] = error
    result["historical_anchor_max_alc_error_by_domain"] = anchor_errors
    write_json(args.output_dir / "verification.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "model_hashes"}, indent=2))


if __name__ == "__main__":
    main()
