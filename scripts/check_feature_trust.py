#!/usr/bin/env python3
"""Audit Stage A's full grids, held-out metrics, exports, and runtime predictions."""
import argparse
from dataclasses import asdict
import hashlib
import itertools
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
sys.path.insert(0, str(ROOT/"scripts"))

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from benchsight.data import ITEM_FIELDS, SUBJECT_FIELDS, load_measurement_db
from benchsight.feature_trust import (
    FeatureTrustStudy, ITEM_SCALES, SUBJECT_MODES, TrustCandidate, choose_trust,
)
from benchsight.features import FeatureConfig
from benchsight.rasch_study import StudyConfig, write_json
from benchsight.semantic import SemanticConfig
from historical_study import restore_historical_study


def check_selections(root, categorical, tolerance):
    found, decisions = set(), []
    for path in sorted((root/"selections").glob("*/trust.json")):
        value = json.loads(path.read_text())
        parent = frozenset(value["parent_ids"])
        assert parent <= set(categorical)
        found.add(parent)
        scores = value["candidates"]
        assert len(scores) == 15
        assert {(s["candidate"]["subject_mode"], s["candidate"]["item_scale"]) for s in scores} == set(
            itertools.product(SUBJECT_MODES, ITEM_SCALES))
        for score in scores:
            assert set(score["parent_ids"]) == parent
            if score["valid"]:
                assert set(score["folds"]) == parent
                expected = sum(f["alc"]*f["curves"] for f in score["folds"].values())/sum(
                    f["curves"] for f in score["folds"].values())
                assert abs(expected-score["alc"]) < 1e-12
            else:
                assert score.get("failure"), "Failed candidates need an explicit reason"
        subject = choose_trust([s for s in scores if s["candidate"]["item_scale"] == 1], tolerance)
        trust = choose_trust([s for s in scores if s["candidate"]["subject_mode"] ==
                              subject["candidate"]["subject_mode"]], tolerance)
        assert value["selected_subject"] == subject
        assert value["selected_trust"] == trust
        heldout = set(categorical)-parent
        assert len(heldout) in (0, 1)
        for stage, selection in (("subject", subject), ("trust", trust)):
            eligible = [s for s in scores if s["valid"] and (
                s["candidate"]["item_scale"] == 1 if stage == "subject" else
                s["candidate"]["subject_mode"] == subject["candidate"]["subject_mode"])]
            raw_best = min(eligible, key=lambda s: s["alc"])
            decisions.append({
                "heldout": next(iter(heldout)) if heldout else "final_public_fit",
                "stage": stage, "inner_alc": selection["alc"],
                "subject_mode": selection["candidate"]["subject_mode"],
                "item_scale": selection["candidate"]["item_scale"],
                "invalid_candidates": sum(not s["valid"] for s in scores),
                "raw_best_inner_alc": raw_best["alc"],
                "selected_minus_raw_best": selection["alc"]-raw_best["alc"],
                "raw_best_subject_mode": raw_best["candidate"]["subject_mode"],
                "raw_best_item_scale": raw_best["candidate"]["item_scale"],
                "eligible_score_range": max(s["alc"] for s in eligible)-raw_best["alc"],
            })
            if heldout:
                benchmark = next(iter(heldout))
                cfg = json.loads((root/"evaluations"/f"selected_{stage}"/benchmark/"configuration.json").read_text())
                assert cfg["candidate"] == selection["candidate"]
                assert set(cfg["training_ids"]) == parent
    expected = {frozenset(categorical)} | {
        frozenset(set(categorical)-{b}) for b in categorical}
    assert found == expected, "Missing or extra nested selection contexts"
    return decisions


def check_metrics(root, categorical):
    maximum = 0.
    pair_keys = ["fold_benchmark", "benchmark_id", "subject_id", "seed", "budget"]
    for stage in ("subject", "trust"):
        for benchmark in categorical:
            folder = root/"evaluations"/f"selected_{stage}"/benchmark
            p = pd.read_parquet(folder/"predictions.parquet")
            b = pd.read_parquet(folder/"budgets.parquet")
            assert p.probability.between(0, 1).all()
            assert not p.duplicated(pair_keys+["input_id"]).any()
            p["weighted_loss"] = p.response_count*(p.response_variance+(p.probability-p.response_mean)**2)
            aggregate = p.groupby(pair_keys).agg(loss=("weighted_loss", "sum"), count=("response_count", "sum"))
            aggregate["recomputed"] = aggregate.loss/aggregate["count"]
            merged = b.merge(aggregate.reset_index(), on=pair_keys, validate="one_to_one")
            assert len(merged) == len(b) == len(aggregate)
            error = float(abs(merged.brier-merged.recomputed).max())
            maximum = max(maximum, error)
            assert error < 1e-12
    return maximum


def check_runtime(study):
    comparisons, maximum = 0, 0.
    def pair(row):
        return [{f: row.get(f, "") for f in SUBJECT_FIELDS},
                {f: row.get(f, "") for f in ITEM_FIELDS}]
    for benchmark in study.categorical:
        train = tuple(b for b in study.categorical if b != benchmark)
        selection = study.select_trust(train)
        for stage in ("subject", "trust"):
            candidate = TrustCandidate.from_dict(selection[f"selected_{stage}"]["candidate"])
            model = study.model(train, candidate)
            assert benchmark not in model.study_training_ids_
            saved = pd.read_parquet(study.output/"evaluations"/f"selected_{stage}"/benchmark/"predictions.parquet")
            for prepared in study.protocols(benchmark)[:2]:
                protocol = prepared["protocol"]
                for budget in (0, 1, 31):
                    labels = [[pair(a.input), a.outcome] for a in protocol.acquisition_labels[:budget]]
                    rows = saved[(saved.subject_id == protocol.subject_id) &
                                 (saved.seed == protocol.seed) & (saved.budget == budget)].set_index("input_id")
                    for target in protocol.evaluation_inputs[:2]:
                        actual = model.predict_input(pair(target), labels)
                        error = abs(actual-float(rows.loc[target["input_id"], "probability"]))
                        maximum = max(maximum, error)
                        comparisons += 1
                        assert error < 1e-10
    return {"comparisons": comparisons, "max_absolute_error": maximum}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=ROOT/"artifacts/results/feature-trust-a")
    args = parser.parse_args()
    root = args.study
    manifest = json.loads((root/"manifest.json").read_text())
    for name, sha in manifest["source"].items():
        assert hashlib.sha256((ROOT/"src/benchsight"/name).read_bytes()).hexdigest() == sha, name
    config = dict(manifest["config"])
    feature = dict(config.pop("features"))
    feature["semantic"] = SemanticConfig(**feature["semantic"])
    for key in ("seeds", "l2_values", "multipliers", "priors", "calibrations"):
        config[key] = tuple(config[key])
    config = StudyConfig(**config, features=FeatureConfig(**feature))
    with threadpool_limits(limits=1):
        print("Loading data for independent runtime and provenance checks", flush=True)
        study = restore_historical_study(
            FeatureTrustStudy, load_measurement_db(ROOT/"data/measurement-db"), root, config)
        decisions = check_selections(root, study.categorical, config.tie_tolerance)
        metric_error = check_metrics(root, study.categorical)
        runtime = check_runtime(study)
        exported = json.loads((root/"stage_a_model_manifest.json").read_text())
        assert hashlib.sha256((root/"stage_a_model.joblib").read_bytes()).hexdigest() == exported["artifact_sha256"]
        selection = study.select_trust(study.categorical)
        assert exported["selection"] == selection["selected_trust"]
        candidate = TrustCandidate.from_dict(exported["selection"]["candidate"])
        model = joblib.load(root/"stage_a_model.joblib")
        expected = study.model(study.categorical, candidate)
        assert model.groups == expected.groups and model.intercept_ == expected.intercept_
        assert model.trust_ == expected.trust_
        for group in model.groups:
            np.testing.assert_array_equal(model.coef_[group], expected.coef_[group])
    summary = pd.read_csv(root/"aggregate.csv").set_index("model")
    expected_models = {"selected_subject", "selected_trust", "random_acquisition_beta_binomial"} | {
        f"fixed_{subject}_k{scale:g}" for subject, scale in itertools.product(SUBJECT_MODES, ITEM_SCALES)}
    assert set(summary.index) == expected_models
    assert summary.folds.eq(len(study.categorical)).all()
    expected_curves = sum(len(study.protocols(b)) for b in study.categorical)
    assert summary.curves.eq(expected_curves).all()
    pd.DataFrame(decisions).to_csv(root/"selected_configurations.csv", index=False)
    result = {"complete_stage_a": True, "selection_contexts": len(decisions)//2,
              "outer_models": len(summary), "curves_per_model": expected_curves,
              "recomputed_brier_max_error": metric_error, "runtime": runtime,
              "audit_scope": "Stage A only; the complete feature study also requires Stage B evidence"}
    write_json(root/"verification.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
