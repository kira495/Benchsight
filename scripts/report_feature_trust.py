#!/usr/bin/env python3
"""Matched Stage A results and descriptive subject-by-task residuals.

Task descriptors are outcome-blind and predeclared in this script. Residual
contrasts remove a subject's overall level by comparing a tag against its
complement within the same subject/seed/budget. Seeds are averaged, not counted
as independent subjects. This is diagnosis, not an interaction significance test.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
sys.path.insert(0, str(ROOT/"scripts"))

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from benchsight.data import load_measurement_db
from benchsight.feature_trust import FeatureTrustStudy, TrustCandidate
from benchsight.features import FeatureConfig, clean, parse_metadata, structured_features
from benchsight.rasch_study import StudyConfig, write_json
from benchsight.semantic import SemanticConfig
from historical_study import restore_historical_study


def descriptors(inputs):
    rows = []
    # Deduplicate text parsing without using any label or outcome statistic.
    text_cache, metadata_cache = {}, {}
    for row in inputs.to_dict("records"):
        text, metadata = clean(row.get("item_content")), clean(row.get("item_features"))
        if text not in text_cache:
            f = structured_features("item_structure", (text,))
            text_cache[text] = {
                **{f"hint_{k}": int(f[f"hint/{k}"]) for k in ("code", "math", "web", "document", "image", "url")},
                "long_text": int(len(text) > 8192),
                "short_text": int(len(text) < 2000),
                "code_fence": int(f["code_fences"] > 0),
            }
        if metadata not in metadata_cache:
            parsed = parse_metadata(metadata)
            metadata_cache[metadata] = {
                "language": parsed.get("language", parsed.get("lang", "<missing>")),
                "task_type": parsed.get("task_type", "<missing>"),
                "domain": parsed.get("domain", "<missing>"),
            }
        rows.append({
            "input_id": row["input_id"], "item_id": row["item_id"],
            **text_cache[text], **metadata_cache[metadata],
        })
    return pd.DataFrame(rows)


def residual_tables(predictions, info):
    data = predictions.merge(info, on="input_id", validate="many_to_one")
    data["residual"] = data.response_mean-data.probability
    pair_keys = ["benchmark_id", "subject_id", "seed", "budget"]
    data["weighted_residual"] = data.response_count*data.residual
    cells = []
    flags = [c for c in info if c.startswith("hint_")] + ["long_text", "short_text", "code_fence"]
    for flag in flags:
        grouped = data.groupby(pair_keys+[flag]).agg(
            weighted_residual=("weighted_residual", "sum"),
            weight=("response_count", "sum"), inputs=("input_id", "nunique"),
        ).reset_index()
        grouped["mean_residual"] = grouped.weighted_residual/grouped.weight
        one = grouped[grouped[flag].eq(1)].drop(columns=flag)
        zero = grouped[grouped[flag].eq(0)].drop(columns=flag)
        matched = one.merge(zero, on=pair_keys, suffixes=("_tag", "_other"), validate="one_to_one")
        matched["contrast"] = matched.mean_residual_tag-matched.mean_residual_other
        matched["descriptor"] = flag
        matched["supported"] = (matched.inputs_tag >= 15) & (matched.inputs_other >= 15)
        cells.append(matched)
    cells = pd.concat(cells, ignore_index=True)
    supported = cells[cells.supported]
    subject_keys = ["benchmark_id", "subject_id", "budget", "descriptor"]
    subject = supported.groupby(subject_keys).agg(
        contrast=("contrast", "mean"), seed_count=("seed", "nunique"),
        min_tag_inputs=("inputs_tag", "min"), min_other_inputs=("inputs_other", "min"),
        positive_seeds=("contrast", lambda x: int((x > 0).sum())),
        negative_seeds=("contrast", lambda x: int((x < 0).sum())),
    ).reset_index()
    subject["same_sign_all_seeds"] = ((subject.positive_seeds == subject.seed_count) |
                                      (subject.negative_seeds == subject.seed_count))
    summary = subject.groupby(["benchmark_id", "budget", "descriptor"]).agg(
        subjects=("subject_id", "nunique"), mean_contrast=("contrast", "mean"),
        between_subject_sd=("contrast", "std"), min_contrast=("contrast", "min"),
        max_contrast=("contrast", "max"), stable_sign_subjects=("same_sign_all_seeds", "sum"),
    ).reset_index()
    summary["descriptive_support"] = summary.subjects >= 3
    # Collapse seed replication first, then aggregate each subject's item residual.
    item = data.groupby(["benchmark_id", "subject_id", "item_id", "budget"]).agg(
        residual=("residual", "mean"), probability=("probability", "mean"),
        outcome=("response_mean", "mean"), represented_inputs=("input_id", "nunique"),
    ).reset_index()
    items = item.groupby(["benchmark_id", "item_id", "budget"]).agg(
        mean_residual=("residual", "mean"), mean_probability=("probability", "mean"),
        mean_outcome=("outcome", "mean"), subjects=("subject_id", "nunique"),
    ).reset_index()
    items["absolute_mean_residual"] = items.mean_residual.abs()
    return cells, subject, summary, items


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=ROOT/"artifacts/results/feature-trust-a")
    parser.add_argument("--inner-residuals", action="store_true",
                        help="Also export selected-model training-side cross-fit predictions and diagnostics")
    args = parser.parse_args()
    root = args.study
    pairs = pd.read_parquet(root/"pair_alc.parquet")
    keys = ["fold_benchmark", "benchmark_id", "subject_id", "seed"]
    reference = pairs[pairs.model.eq("fixed_full_k1")][keys+["brier_alc"]]
    matched = pairs.merge(reference, on=keys, suffixes=("", "_reference"), validate="many_to_one")
    matched["delta_vs_full_k1"] = matched.brier_alc-matched.brier_alc_reference
    matched.groupby("model").agg(
        delta_vs_full_k1=("delta_vs_full_k1", "mean"),
        curves=("delta_vs_full_k1", "size"),
    ).to_csv(root/"matched_vs_full.csv")
    matched.groupby(["model", "fold_benchmark"]).delta_vs_full_k1.mean().to_csv(root/"matched_by_benchmark.csv")
    # Matched subject-only contrasts and scale-only contrasts are available in
    # the full fixed grid; no differences in folds/pair weights are introduced.
    summary = pd.read_csv(root/"aggregate.csv")
    budgets = pd.read_parquet(root/"budget_metrics.parquet")
    budgets.groupby(["model", "budget"]).agg(
        brier=("brier", "mean"), item_gain=("item_gain", "mean"),
        auc=("auc", "mean"), auc_defined_pairs=("auc_defined", "sum"),
    ).to_csv(root/"ranking_and_item_gain.csv")
    with threadpool_limits(limits=1):
        print("Loading data for outcome-blind task descriptors", flush=True)
        dataset = load_measurement_db(ROOT/"data/measurement-db")
        info = descriptors(dataset.inputs[dataset.inputs.benchmark_id.isin(
            dataset.benchmarks.loc[dataset.benchmarks.categorical, "benchmark_id"])])
        sets = {"outer_selected_trust": [
            pd.read_parquet(p) for p in sorted((root/"evaluations/selected_trust").glob("*/predictions.parquet"))
        ]}
        if args.inner_residuals:
            cfg = dict(json.loads((root/"manifest.json").read_text())["config"])
            feature = cfg.pop("features")
            feature["semantic"] = SemanticConfig(**feature["semantic"])
            for key in ("seeds", "l2_values", "multipliers", "priors", "calibrations"):
                cfg[key] = tuple(cfg[key])
            study = restore_historical_study(
                FeatureTrustStudy, dataset, root, StudyConfig(**cfg, features=FeatureConfig(**feature)),
                progress=lambda message: print(message, flush=True))
            for outer in study.categorical:
                parent = tuple(b for b in study.categorical if b != outer)
                candidate = TrustCandidate.from_dict(study.select_trust(parent)["selected_trust"]["candidate"])
                name = f"inner_without_{outer}"
                frames = []
                for heldout in parent:
                    training = tuple(b for b in parent if b != heldout)
                    print(f"Export residual cross-fit: outer={outer}; inner={heldout}", flush=True)
                    # Extra depth keeps training-side diagnostics out of the
                    # outer-result aggregator's model/benchmark glob.
                    export = f"_diagnostics/{name}"
                    folder = root/"evaluations"/export/heldout
                    if (folder/"predictions.parquet").exists():
                        saved = json.loads((folder/"configuration.json").read_text())
                        assert TrustCandidate.from_dict(saved["candidate"]) == candidate
                        assert set(saved["training_ids"]) == set(training)
                    else:
                        study.evaluate(training, candidate, heldout, export=export, predictions=True)
                    frames.append(pd.read_parquet(folder/"predictions.parquet"))
                sets[name] = frames
        destination = root/"residuals"
        destination.mkdir(exist_ok=True)
        coverage = []
        for name, frames in sets.items():
            predictions = pd.concat(frames, ignore_index=True)
            tables = residual_tables(predictions, info)
            for suffix, frame in zip(("pair_seed_contrasts", "subject_contrasts", "task_summary", "item_errors"), tables):
                frame.to_parquet(destination/f"{name}_{suffix}.parquet", index=False)
            coverage.append({"set": name, "rows": len(predictions), "supported_subject_budget_descriptor_cells": len(tables[1]),
                             "task_cells_at_least_three_subjects": int(tables[2].descriptive_support.sum()),
                             "role": "descriptive; not an interaction gate or confirmatory test"})
        write_json(destination/"coverage.json", coverage)
        for field in ("language", "task_type", "domain"):
            info[field].value_counts(dropna=False).rename("canonical_inputs").to_csv(destination/f"metadata_{field}_coverage.csv")
    lines = [
        "# Controlled subject functions and item trust — Stage A", "",
        "Conditional development results on four previously examined domains.",
        "Selection uses inner folds; the fixed V2 anchor was chosen in earlier public-data research.", "",
        "| Model | ALC | B0 | B31 |", "|---|---:|---:|---:|",
    ]
    for row in summary.sort_values("alc").itertuples():
        lines.append(f"| {row.model} | {row.alc:.6f} | {row.b0:.6f} | {row.b31:.6f} |")
    lines += ["", "Fixed-arm rows are diagnostics, not an outer-selected winner.",
              "Positive item shrinkage preserves ranking. Use ranking_and_item_gain.csv to distinguish ranking from scale.",
              "Selection uses a 0.0001 near-tie tolerance favoring simpler subject functions and smaller item scales.",
              "A zero selected scale is not necessarily the strict score minimum; inspect selected_configurations.csv for raw minima and margins.",
              "Residual contrasts compare a task flag against its complement within subject, seed, and budget.",
              "Support requires at least 15 distinct inputs on each side; seed results are averaged within subject.",
              "Task hints are noisy, overlapping text descriptors, not verified task taxonomy.",
              "Between-subject variation is descriptive: support does not establish a useful interaction.",
              "Inner residuals exclude their named outer domain but use an inner-selected model; they are exploratory.",
              "Finer feature experiments and a predeclared training-side interaction gate remain to be run.", ""]
    (root/"feature_trust_summary.md").write_text("\n".join(lines))
    print(json.dumps(coverage, indent=2))


if __name__ == "__main__":
    main()
