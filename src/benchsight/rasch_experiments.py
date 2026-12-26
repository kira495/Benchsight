"""Benchmark-held-out, refitted group ablations for feature Rasch."""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
from time import perf_counter
from typing import Callable

import joblib
import numpy as np
import pandas as pd

from .baselines import BetaBinomialBaseline, ConstantBaseline, model_family
from .data import CanonicalDataset, SUBJECT_FIELDS
from .experiments import ExperimentConfig, ExperimentResults, _aggregate_results
from .features import FEATURE_GROUPS, FeatureConfig, RaschFeatures, clean
from .rasch import FeatureRaschModel, RaschConfig
from .simulator import build_protocols, evaluate_baseline


@dataclass(frozen=True)
class RaschExperimentConfig(ExperimentConfig):
    seeds: tuple[int, ...] = (0, 1, 2)
    baselines: tuple[str, ...] = ("constant_0_5", "random_acquisition_beta_binomial")
    groups: tuple[str, ...] = FEATURE_GROUPS
    ablations: bool = True
    rasch: RaschConfig = RaschConfig()
    features: FeatureConfig = FeatureConfig()


def ablation_deltas(budget: pd.DataFrame, pairs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Matched removal-minus-full differences; positive means the group helped.

Models are retrained after removal. Seeds are averaged within pairs first;
benchmarks are reported individually because repeated seeds are not new tasks.
"""
    keys = ["fold_benchmark", "benchmark_id", "subject_id", "seed"]
    full = pairs[pairs.baseline.eq("feature_rasch")][keys + ["brier_alc"]]
    base0 = budget[budget.baseline.eq("feature_rasch") & budget.budget.eq(0)][keys + ["brier"]]
    rows = []
    for name, removed in pairs[pairs.baseline.str.startswith("rasch_without_")].groupby("baseline"):
        compared = removed.merge(full, on=keys, suffixes=("_removed", "_full"), validate="one_to_one")
        b0 = budget[budget.baseline.eq(name) & budget.budget.eq(0)].merge(base0, on=keys, suffixes=("_removed", "_full"), validate="one_to_one")
        compared["delta_brier_alc"] = compared.brier_alc_removed - compared.brier_alc_full
        b0["delta_brier_b0"] = b0.brier_removed - b0.brier_full
        compared = compared.merge(b0[keys + ["delta_brier_b0"]], on=keys, validate="one_to_one")
        compared["removed_group"] = name.removeprefix("rasch_without_")
        rows.append(compared[["removed_group", *keys, "delta_brier_alc", "delta_brier_b0"]])
    if not rows:
        return pd.DataFrame(), pd.DataFrame()
    matched = pd.concat(rows, ignore_index=True)
    pair_means = matched.groupby(["removed_group", "fold_benchmark", "benchmark_id", "subject_id"], as_index=False)[["delta_brier_alc", "delta_brier_b0"]].mean()
    per_fold = pair_means.groupby(["removed_group", "fold_benchmark"], as_index=False).agg(
        delta_brier_alc=("delta_brier_alc", "mean"), delta_brier_b0=("delta_brier_b0", "mean"),
        pairs=("subject_id", "size"),
    )
    summary = pair_means.groupby("removed_group", as_index=False).agg(
        delta_brier_alc=("delta_brier_alc", "mean"), delta_brier_b0=("delta_brier_b0", "mean"),
        pair_fraction_helped=("delta_brier_alc", lambda values: float((values > 0).mean())),
    )
    counts = per_fold.groupby("removed_group").delta_brier_alc.agg(
        benchmarks_helped=lambda values: int((values > 0).sum()), benchmarks="size",
    ).reset_index()
    summary = summary.merge(counts, on="removed_group").sort_values("delta_brier_alc", ascending=False)
    return summary.reset_index(drop=True), per_fold


def _pair_attributes(evaluation: CanonicalDataset, training: CanonicalDataset) -> pd.DataFrame:
    seen_names = set(training.inputs.normalized_name.map(lambda value: clean(value).lower())) - {""}
    seen_families = {model_family(row.get("normalized_name"), row.get("provider")) for row in training.inputs[["normalized_name", "provider"]].drop_duplicates().to_dict("records")} - {""}
    rows = []
    for (benchmark, subject), inputs in evaluation.inputs.groupby(["benchmark_id", "subject_id"]):
        record = inputs.iloc[0].to_dict()
        name = clean(record.get("normalized_name")).lower()
        family = model_family(record.get("normalized_name"), record.get("provider"))
        rows.append({
            "benchmark_id": benchmark, "subject_id": subject,
            "model_seen_in_training": bool(name and name in seen_names),
            "family_seen_in_training": bool(family and family in seen_families),
            "subject_missing_fields": sum(not clean(record.get(field)) for field in SUBJECT_FIELDS),
            "median_item_chars": float(inputs.item_content.str.len().median()),
        })
    return pd.DataFrame(rows)


def _write_report(results: ExperimentResults, output: Path, diagnostics: list[dict]) -> None:
    results.write(output)
    summary, folds = ablation_deltas(results.budget_metrics, results.pair_alc)
    summary.to_csv(output / "ablation_summary.csv", index=False)
    folds.to_csv(output / "ablation_by_benchmark.csv", index=False)
    benchmark_metrics = results.budget_metrics.groupby(["baseline", "fold_benchmark", "budget"], as_index=False)[["brier", "ece"]].mean()
    benchmark_metrics.to_csv(output / "benchmark_metrics.csv", index=False)
    results.pair_alc.groupby(["baseline", "fold_benchmark"], as_index=False)[["brier_alc", "ece_alc"]].mean().to_csv(output / "benchmark_alc.csv", index=False)
    strata = []
    for attribute in ("model_seen_in_training", "family_seen_in_training", "subject_missing_fields"):
        if attribute in results.pair_alc:
            frame = results.pair_alc.groupby(["baseline", attribute], as_index=False).agg(brier_alc=("brier_alc", "mean"), pair_seeds=("brier_alc", "size"))
            frame = frame.rename(columns={attribute: "value"})
            frame["attribute"] = attribute
            strata.append(frame)
    if strata:
        pd.concat(strata).to_csv(output / "stratified_alc.csv", index=False)
    (output / "fit_diagnostics.json").write_text(json.dumps(diagnostics, indent=2) + "\n")
    lines = [results.summary_markdown().replace("# Sanity baseline results", "# Feature Rasch: grouped ablations"),
        "## Refitted feature-group removals", "",
        "Deltas are **removed group minus full model** on matched held-out pairs/seeds. "
        "Positive means removing the group hurt. This measures conditional group value, not individual coefficient importance.", "",
        "| Removed group | Δ Brier ALC | Δ B0 | Benchmarks helped by group |", "|---|---:|---:|---:|",
    ]
    for row in summary.to_dict("records"):
        lines.append(f"| {row['removed_group']} | {row['delta_brier_alc']:+.6f} | {row['delta_brier_b0']:+.6f} | {row['benchmarks_helped']}/{row['benchmarks']} |")
    lines.extend(["", "## Interpretation and limits", "",
        "- Vocabulary/IDF and all weights are fitted only on training benchmarks. Entire groups are removed and the remaining coefficients are refitted from zero.",
        "- All variants share the same item splits and random nested acquisition trajectories. Split seeds are repeated measurements, not independent held-out benchmarks.",
        "- Pair-equal soft cross-entropy preserves fractional outcomes and trial multiplicity within each pair. Fractional judge quality is useful auxiliary supervision, but is not assumed to be a binary success probability or a binomial count.",
        "- Hyperparameters and feature groups are fixed for this exploratory run. Using its ablation results to select a model requires a fresh validation design or nested benchmark validation to estimate selection performance.",
        "- Correlated groups can substitute for one another. A weak leave-one-group-out delta does not establish that the group has no information.",
        "- See benchmark_alc.csv and ablation_by_benchmark.csv for transfer failures hidden by the pair-weighted aggregate, and stratified_alc.csv for subject novelty/missingness.",
        f"- Optimizer convergence: {sum(bool(row['converged']) for row in diagnostics)}/{len(diagnostics)} fits. See fit_diagnostics.json.",
        "- full_model.joblib (when present) is the all-public-data full-feature fit, not an artifact selected using held-out labels.", "",
    ])
    (output / "summary.md").write_text("\n".join(lines))


def run_feature_rasch_experiments(
    dataset: CanonicalDataset, config: RaschExperimentConfig, output_dir: Path,
    *, progress: Callable[[str], None] = print,
) -> ExperimentResults:
    if not config.seeds or len(set(config.seeds)) != len(config.seeds):
        raise ValueError("Provide distinct split seeds")
    if not config.groups or not set(config.groups).issubset(FEATURE_GROUPS):
        raise ValueError("Provide at least one known feature group")
    if config.baselines != ("constant_0_5", "random_acquisition_beta_binomial"):
        raise ValueError("This runner uses the constant and Beta-binomial controls")
    output_dir.mkdir(parents=True, exist_ok=True)
    budgets, pairs, diagnostics = [], [], []
    universe = dataset.select(outcome_scope=config.evaluation_scope)
    for heldout in universe.benchmark_ids:
        evaluation = universe.select(benchmark_ids=[heldout])
        protocols = {seed: build_protocols(evaluation, seed=seed, min_items=config.min_items, max_labels=config.max_labels) for seed in config.seeds}
        if not any(protocols.values()):
            continue
        progress(f"[{heldout}] building training-only features")
        training = dataset.select(benchmark_ids=[b for b in dataset.benchmark_ids if b != heldout], outcome_scope=config.training_scope)
        features = RaschFeatures(config.groups, config.features)
        encoded = features.fit_transform(training.inputs.to_dict("records"))
        evaluation_records = evaluation.inputs.to_dict("records")
        evaluation_encoded = features.transform(evaluation_records)
        progress(f"[{heldout}] features ready; evaluating controls and {1 + len(config.groups) if config.ablations else 1} fitted variants")
        attributes = _pair_attributes(evaluation, training)

        def evaluate(model):
            for seed in config.seeds:
                if not protocols[seed]:
                    continue
                budget, pair = evaluate_baseline(model, protocols[seed], fold_benchmark=heldout)
                budgets.append(budget)
                pairs.append(pair.merge(attributes, on=["benchmark_id", "subject_id"], validate="many_to_one"))

        for control in (ConstantBaseline(), BetaBinomialBaseline()):
            evaluate(control.fit(training))
        variants = [("feature_rasch", config.groups)]
        if config.ablations:
            variants.extend((f"rasch_without_{group}", tuple(g for g in config.groups if g != group)) for group in config.groups)
        for name, groups in variants:
            start = perf_counter()
            model = FeatureRaschModel(groups=groups, config=config.rasch, feature_config=config.features, name=name)
            model.fit_encoded(training, features, encoded)
            diagnostics.append({"fold_benchmark": heldout, "baseline": name, "fit_seconds": perf_counter() - start, **model.fit_diagnostics_})
            model.cache_encoded(evaluation_records, evaluation_encoded)
            evaluate(model)
            if name == "feature_rasch":
                static = copy(model)
                static.config = replace(config.rasch, adapt=False)
                static.name = "feature_rasch_no_update"
                evaluate(static)
            score = pd.concat(pairs).query("baseline == @name and fold_benchmark == @heldout").brier_alc.mean()
            progress(f"[{heldout}] {name}: ALC={score:.6f}, fit={diagnostics[-1]['fit_seconds']:.1f}s, converged={model.fit_diagnostics_['converged']}")
        budget_frame, pair_frame = pd.concat(budgets, ignore_index=True), pd.concat(pairs, ignore_index=True)
        results = ExperimentResults(budget_frame, pair_frame, _aggregate_results(budget_frame, pair_frame), config, dict(dataset.stats))
        _write_report(results, output_dir, diagnostics)
    if not budgets:
        raise ValueError("No eligible subject–benchmark pairs")
    return results


def save_full_model(dataset: CanonicalDataset, config: RaschExperimentConfig, output: Path) -> FeatureRaschModel:
    model = FeatureRaschModel(groups=config.groups, config=config.rasch, feature_config=config.features)
    model.fit(dataset.select(outcome_scope=config.training_scope))
    joblib.dump(model, output / "full_model.joblib", compress=3)
    package = Path(__file__).parent
    manifest = {
        "dataset_revision": dataset.stats.get("revision"),
        "artifact_sha256": hashlib.sha256((output / "full_model.joblib").read_bytes()).hexdigest(),
        "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(package.glob("*.py"))},
        "fit": model.fit_diagnostics_,
    }
    (output / "model_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return model
