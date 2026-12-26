#!/usr/bin/env python3
"""Matched feature-group strengths/weaknesses and gated-interaction results."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
import numpy as np
import pandas as pd
from benchsight.rasch_study import write_json


def report(root, stage_a=None):
    pairs = pd.read_parquet(root/"pair_alc.parquet")
    budgets = pd.read_parquet(root/"budget_metrics.parquet")
    keys = ["benchmark_id", "subject_id", "seed"]
    reference = pairs[pairs.model.eq("fixed_full")][keys+["brier_alc"]]
    matched = pairs.merge(reference, on=keys, suffixes=("", "_reference"), validate="many_to_one")
    matched["delta_alc"] = matched.brier_alc-matched.brier_alc_reference
    matched.to_parquet(root/"matched_feature_deltas.parquet", index=False)
    feature_summary = matched.groupby("model").agg(
        delta_alc=("delta_alc", "mean"), curves=("delta_alc", "size"),
        benchmarks=("benchmark_id", "nunique"),
    )
    domain = matched.groupby(["model", "benchmark_id"]).delta_alc.mean().unstack()
    feature_summary["improved_domains"] = domain.lt(0).sum(axis=1)
    feature_summary["benchmark_equal_delta"] = domain.mean(axis=1)
    feature_summary.to_csv(root/"feature_group_effects.csv")
    domain.to_csv(root/"feature_group_effects_by_benchmark.csv")
    budgets.groupby(["model", "benchmark_id", "budget"]).agg(
        brier=("brier", "mean"), item_gain=("item_gain", "mean"),
        auc=("auc", "mean"), auc_defined=("auc_defined", "sum"),
    ).to_csv(root/"ranking_and_item_gain.csv")
    interaction_rows, gate_rows = [], []
    for path in sorted((root/"selections").glob("*/refinement.json")):
        selection = json.loads(path.read_text())
        parent = set(selection["parent_ids"])
        all_ids = set(pairs.benchmark_id.unique())
        outer = sorted(all_ids-parent)
        name = outer[0] if outer else "final_public_fit"
        base = selection["additive"]["selected"]
        for score in selection["interaction_candidates"]:
            interaction_rows.append({
                "heldout": name, "gate_opened": selection["gate"]["opened"],
                "penalty_multiplier": score["candidate"]["interaction_penalty"],
                "valid": score["valid"], "failure": score.get("failure"),
                "inner_alc": score.get("alc"),
                "delta_from_matched_additive": score.get("alc", np.nan)-base["alc"],
                "selected": score == selection["selected"],
            })
        for fold in selection["gate"]["folds"]:
            for row in fold["descriptors"]:
                gate_rows.append({"outer_holdout": name, "diagnostic_benchmark": fold["heldout"], **row})
    pd.DataFrame(interaction_rows).to_csv(root/"matched_interaction_trials.csv", index=False)
    pd.DataFrame(gate_rows).to_csv(root/"shared_item_gate_summary.csv", index=False)
    comparison = []
    if stage_a:
        current_manifest = json.loads((root/"manifest.json").read_text())
        previous_manifest = json.loads((stage_a/"manifest.json").read_text())
        assert current_manifest["data"] == previous_manifest["data"]
        assert current_manifest["config"]["seeds"] == previous_manifest["config"]["seeds"]
        assert current_manifest["config"]["min_items"] == previous_manifest["config"]["min_items"]
        previous = pd.read_parquet(stage_a/"pair_alc.parquet")
        for control in ("selected_subject", "selected_trust", "fixed_full_k1"):
            old = previous[previous.model.eq(control)][keys+["brier_alc"]]
            for name in ("fixed_full", "selected_additive", "selected_gated"):
                new = pairs[pairs.model.eq(name)][keys+["brier_alc"]]
                joined = new.merge(old, on=keys, suffixes=("_new", "_old"), validate="one_to_one")
                assert len(joined) == len(new) == len(old), "Comparison protocols must match exactly"
                delta = joined.brier_alc_new-joined.brier_alc_old
                comparison.append({"new": name, "reference": control, "delta_alc": float(delta.mean()),
                                   "max_absolute_pair_delta": float(abs(delta).max()), "curves": len(delta)})
        pd.DataFrame(comparison).to_csv(root/"matched_stage_a_comparisons.csv", index=False)
    aggregate = pd.read_csv(root/"aggregate.csv").sort_values("alc")
    lines = ["# Finer features and gated interactions — Stage B", "",
             "Conditional development results; four repeatedly examined domains. Lower Brier is better.", "",
             "| Model | ALC | B31 | Delta vs full | Improved domains |",
             "|---|---:|---:|---:|---:|"]
    for row in aggregate.itertuples():
        effect = feature_summary.loc[row.model]
        lines.append(f"| {row.model} | {row.alc:.6f} | {row.b31:.6f} | {effect.delta_alc:+.6f} | {int(effect.improved_domains)} |")
    lines += ["", "Each removal/addition is independently refitted at full item strength. Negative delta means improvement.",
              "Fixed-arm outer results diagnose features; they do not choose the exported model.",
              "selected_additive and selected_gated are inner-selected procedures.",
              "Group usefulness is conditional on the retained features, data, and regularization; it is not causal importance.",
              "The shared-item gate is exploratory: subject pairs overlap and are not independent replicates.",
              "Interaction trials are conditional on that training-side gate and remain regularized 63-coefficient models.",
              "A failed gate or losing interaction trial does not establish that all possible interactions are useless.", ""]
    (root/"refinement_summary.md").write_text("\n".join(lines))
    write_json(root/"report_counts.json", {
        "fixed_and_selected_models": len(aggregate), "gate_cells": len(gate_rows),
        "interaction_records": len(interaction_rows), "stage_a_comparisons": len(comparison),
    })
    return feature_summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=ROOT/"artifacts/results/feature-refinement-b")
    parser.add_argument("--stage-a", type=Path, default=ROOT/"artifacts/results/feature-trust-a")
    args = parser.parse_args()
    print(report(args.study, args.stage_a).to_string())


if __name__ == "__main__":
    main()
