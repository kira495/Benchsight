#!/usr/bin/env python3
"""Require complete Stage B evidence, recompute gates/metrics, verify runtime."""
import argparse
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from benchsight.data import ITEM_FIELDS, SUBJECT_FIELDS, load_measurement_db
from benchsight.feature_refinement import (
    FeatureRefinementStudy, RefinedCandidate, arm_name, backbones, choose_refined,
)
from benchsight.features import FeatureConfig
from benchsight.rasch_study import StudyConfig, digest, write_json
from benchsight.refined_features import FINE_GROUPS, INTERACTION, PARENTS, column_groups
from benchsight.residual_gate import GATE_THRESHOLDS, matched_residual_contrasts, summarize_gate
from benchsight.semantic import SemanticConfig


def check_selections(study, *, recompute_gates=True):
    root, categorical = study.output, set(study.categorical)
    seen, decisions = set(), []
    expected_grid = {digest(asdict(replace(c, item_scale=k)))
                     for c in backbones() for k in (0., .5, 1.)}
    for path in sorted((root/"selections").glob("*/refinement.json")):
        selection = json.loads(path.read_text())
        parent = frozenset(selection["parent_ids"])
        assert parent <= categorical
        seen.add(parent)
        scores = selection["additive"]["candidates"]
        assert len(scores) == 66
        assert {digest(s["candidate"]) for s in scores} == expected_grid
        for score in scores + selection["interaction_candidates"]:
            assert set(score["parent_ids"]) == parent
            if score["valid"]:
                assert set(score["folds"]) == parent
                expected = sum(f["curves"]*f["alc"] for f in score["folds"].values()) / sum(
                    f["curves"] for f in score["folds"].values())
                assert abs(score["alc"]-expected) < 1e-12
            else:
                assert score.get("failure")
        additive = choose_refined(scores, study.config.tie_tolerance)
        assert additive == selection["additive"]["selected"]
        gate = selection["gate"]
        assert gate["thresholds"] == GATE_THRESHOLDS
        assert set(gate["parent_ids"]) == parent
        folder = root/"gates"/digest(study.provenance(parent))
        assert json.loads((folder/"gate.json").read_text()) == gate
        assert {f["heldout"] for f in gate["folds"]} == parent
        for fold in gate["folds"]:
            training = tuple(sorted(parent-{fold["heldout"]}))
            assert tuple(fold["training_ids"]) == training
            base_path = root/"cache/models"/f"{study.key(training, RefinedCandidate(), 'model')}.joblib"
            assert base_path.exists(), "Missing gate cross-fit model; audit must not repair it"
            saved = pd.read_parquet(folder/f"{fold['heldout']}_contrasts.parquet")
            assert summarize_gate(saved) == fold["descriptors"]
            if recompute_gates:
                z = study.logits(training, RefinedCandidate(), fold["heldout"])
                actual = matched_residual_contrasts(study.subset([fold["heldout"]]).inputs, z)
                pd.testing.assert_frame_equal(saved, actual, check_exact=False, atol=1e-12, rtol=1e-12)
        opened = any(d["opens_gate"] for f in gate["folds"] for d in f["descriptors"])
        assert opened == gate["opened"]
        trials = selection["interaction_candidates"]
        assert trials[0] == additive
        expected_trials = {digest(additive["candidate"])}
        if opened:
            base = RefinedCandidate.from_dict(additive["candidate"])
            expected_trials |= {digest(asdict(replace(base, interaction_penalty=p))) for p in (.01, .1, 1.)}
        assert len(trials) == (4 if opened else 1)
        assert {digest(t["candidate"]) for t in trials} == expected_trials
        assert choose_refined(trials, study.config.tie_tolerance) == selection["selected"]
        heldout = categorical-parent
        assert len(heldout) in (0, 1)
        for name, chosen in (("selected_additive", additive), ("selected_gated", selection["selected"])):
            eligible = scores if name == "selected_additive" else trials
            best = min(s["alc"] for s in eligible if s["valid"])
            decisions.append({
                "heldout": next(iter(heldout)) if heldout else "final_public_fit",
                "stage": name, "gate_opened": opened, "inner_alc": chosen["alc"],
                "selected_minus_strict_minimum": chosen["alc"]-best,
                "invalid_additive_candidates": sum(not s["valid"] for s in scores),
                "invalid_interaction_candidates": sum(not s["valid"] for s in trials[1:]),
                **chosen["candidate"],
            })
            if heldout:
                benchmark = next(iter(heldout))
                cfg = json.loads((root/"evaluations"/name/benchmark/"configuration.json").read_text())
                assert cfg["candidate"] == chosen["candidate"]
                assert set(cfg["training_ids"]) == parent
    assert seen == {frozenset(categorical)} | {frozenset(categorical-{b}) for b in categorical}
    return decisions


def check_ablation_fits(study):
    checked = []
    for benchmark in study.categorical:
        train = tuple(b for b in study.categorical if b != benchmark)
        features, encoded = study.features(train)
        for parent, children in PARENTS.items():
            widths = [len(features.columns[g]) for g in children]
            assert sum(widths) == sum(encoded[g].matrix.shape[1] for g in children)
            expected = column_groups(parent, features.parent.blocks[parent], sum(widths))
            for g in children:
                np.testing.assert_array_equal(expected[g], features.columns[g])
        for candidate in backbones():
            name = arm_name(candidate)
            folder = study.output/"evaluations"/name/benchmark
            cfg = json.loads((folder/"configuration.json").read_text())
            assert RefinedCandidate.from_dict(cfg["candidate"]) == candidate
            assert set(cfg["training_ids"]) == set(train)
            path = study.output/"cache/models"/f"{study.key(train, candidate, 'model')}.joblib"
            model = joblib.load(path)  # No fitting to repair missing evidence.
            assert tuple(model.study_training_ids_) == train
            assert model.groups == candidate.groups()
            assert set(model.coef_) == set(candidate.groups())
            assert model.fit_diagnostics_["converged"]
            assert model.fit_diagnostics_["groups"] == list(model.groups)
            assert INTERACTION not in model.groups
            checked.append({"benchmark": benchmark, "arm": name, "removed": candidate.removed,
                            "added": candidate.added, "model_key": path.stem})
    assert len(checked) == 4*22 if len(study.categorical) == 4 else len(checked) == len(study.categorical)*22
    return checked


def check_metrics_and_runtime(study):
    maximum, comparisons, runtime_max = 0., 0, 0.
    keys = ["benchmark_id", "subject_id", "seed", "budget"]
    def pair(row):
        return [{f: row.get(f, "") for f in SUBJECT_FIELDS},
                {f: row.get(f, "") for f in ITEM_FIELDS}]
    for benchmark in study.categorical:
        train = tuple(b for b in study.categorical if b != benchmark)
        selection = study.select_refined(train)
        for name, selected in (("selected_additive", selection["additive"]["selected"]),
                               ("selected_gated", selection["selected"])):
            folder = study.output/"evaluations"/name/benchmark
            p, b = pd.read_parquet(folder/"predictions.parquet"), pd.read_parquet(folder/"budgets.parquet")
            assert p.probability.between(0, 1).all()
            assert not p.duplicated(keys+["input_id"]).any()
            p["loss"] = p.response_count*(p.response_variance+(p.probability-p.response_mean)**2)
            sums = p.groupby(keys).agg(loss=("loss", "sum"), count=("response_count", "sum"))
            sums["actual"] = sums.loss/sums["count"]
            merged = b.merge(sums.reset_index(), on=keys, validate="one_to_one")
            assert len(merged) == len(b) == len(sums)
            error = float(abs(merged.actual-merged.brier).max())
            assert error < 1e-12
            maximum = max(maximum, error)
            candidate = RefinedCandidate.from_dict(selected["candidate"])
            fit_path = study.output/"cache/models"/f"{study.key(train, replace(candidate, item_scale=1.), 'model')}.joblib"
            assert fit_path.exists(), "Missing selected model"
            model = study.model(train, candidate)
            for prepared in study.protocols(benchmark)[:2]:
                protocol = prepared["protocol"]
                for budget in (0, 1, 31):
                    labels = [[pair(a.input), a.outcome] for a in protocol.acquisition_labels[:budget]]
                    rows = p[(p.subject_id == protocol.subject_id) & (p.seed == protocol.seed) &
                             (p.budget == budget)].set_index("input_id")
                    for target in protocol.evaluation_inputs[:2]:
                        error = abs(model.predict_input(pair(target), labels) -
                                    float(rows.loc[target["input_id"], "probability"]))
                        comparisons += 1
                        runtime_max = max(runtime_max, error)
                        assert error < 1e-10
    return {"brier_max_error": maximum, "runtime_comparisons": comparisons, "runtime_max_error": runtime_max}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=ROOT/"artifacts/results/feature-refinement-b")
    args = parser.parse_args()
    root = args.study
    manifest = json.loads((root/"manifest.json").read_text())
    for name, sha in manifest["source"].items():
        assert hashlib.sha256((ROOT/"src/benchsight"/name).read_bytes()).hexdigest() == sha
    cfg = dict(manifest["config"])
    feature = cfg.pop("features")
    feature["semantic"] = SemanticConfig(**feature["semantic"])
    for key in ("seeds", "l2_values", "multipliers", "priors", "calibrations"):
        cfg[key] = tuple(cfg[key])
    with threadpool_limits(limits=1):
        print("Load data and independently audit complete refinement study", flush=True)
        study = FeatureRefinementStudy(
            load_measurement_db(ROOT/"data/measurement-db"), root,
            StudyConfig(**cfg, features=FeatureConfig(**feature)), resume=True, progress=lambda _: None,
        )
        decisions = check_selections(study)
        fits = check_ablation_fits(study)
        metrics = check_metrics_and_runtime(study)
        final = json.loads((root/"final_model_manifest.json").read_text())
        assert hashlib.sha256((root/"final_model.joblib").read_bytes()).hexdigest() == final["artifact_sha256"]
        selection = study.select_refined(study.categorical)
        assert final["selection"] == selection["selected"]
        candidate = RefinedCandidate.from_dict(final["selection"]["candidate"])
        fit_path = root/"cache/models"/f"{study.key(study.categorical, replace(candidate, item_scale=1.), 'model')}.joblib"
        assert fit_path.exists(), "Missing final fit"
        expected = study.model(study.categorical, candidate)
        model = joblib.load(root/"final_model.joblib")
        assert model.groups == expected.groups and model.intercept_ == expected.intercept_
        for group in model.groups:
            np.testing.assert_array_equal(model.coef_[group], expected.coef_[group])
        assert model.trust_ == expected.trust_
    summary = pd.read_csv(root/"aggregate.csv")
    assert set(summary.model) == {arm_name(c) for c in backbones()} | {"selected_additive", "selected_gated"}
    curves = sum(len(study.protocols(b)) for b in study.categorical)
    assert summary.folds.eq(len(study.categorical)).all() and summary.curves.eq(curves).all()
    pd.DataFrame(decisions).to_csv(root/"selected_configurations.csv", index=False)
    write_json(root/"verified_refits.json", fits)
    result = {"complete_stage_b": True, "selection_contexts": len(decisions)//2,
              "fixed_refits": len(fits), "outer_models": len(summary), "curves_per_model": curves,
              "gates_opened": sum(d["gate_opened"] for d in decisions if d["stage"] == "selected_gated"),
              **metrics}
    write_json(root/"verification.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
