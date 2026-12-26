"""Leave-one-benchmark-out sanity experiment orchestration."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import pandas as pd

from .baselines import BASELINE_FACTORIES, make_baselines
from .data import CanonicalDataset, OutcomeScope
from .metrics import BUDGETS
from .simulator import build_protocols, evaluate_baseline


@dataclass(frozen=True)
class ExperimentConfig:
    evaluation_scope: OutcomeScope = "categorical"
    training_scope: OutcomeScope = "all"
    seeds: tuple[int, ...] = (0,)
    min_items: int = 80
    max_labels: int = 31
    baselines: tuple[str, ...] = tuple(BASELINE_FACTORIES)


@dataclass(frozen=True)
class ExperimentResults:
    budget_metrics: pd.DataFrame
    pair_alc: pd.DataFrame
    aggregate: pd.DataFrame
    config: ExperimentConfig
    dataset_stats: dict[str, int | str]

    def write(self, output_dir: Path | str) -> None:
        destination = Path(output_dir)
        destination.mkdir(parents=True, exist_ok=True)
        self.budget_metrics.to_csv(destination / "budget_metrics.csv", index=False)
        self.pair_alc.to_csv(destination / "pair_alc.csv", index=False)
        self.aggregate.to_csv(destination / "aggregate.csv", index=False)
        (destination / "config.json").write_text(
            json.dumps(asdict(self.config), indent=2) + "\n", encoding="utf-8"
        )
        (destination / "dataset_stats.json").write_text(
            json.dumps(self.dataset_stats, indent=2) + "\n", encoding="utf-8"
        )
        (destination / "summary.md").write_text(self.summary_markdown(), encoding="utf-8")

    def summary_markdown(self) -> str:
        columns = [
            ("baseline", "Baseline"),
            ("mean_brier_alc", "Brier ALC"),
            ("mean_brier_budget_0", "B0"),
            ("mean_brier_budget_1", "B1"),
            ("mean_brier_budget_3", "B3"),
            ("mean_brier_budget_7", "B7"),
            ("mean_brier_budget_15", "B15"),
            ("mean_brier_budget_31", "B31"),
        ]
        lines = [
            "# Sanity baseline results",
            "",
            f"- Dataset revision: `{self.dataset_stats.get('revision', 'unrecorded')}`",
            f"- Training outcome scope: `{self.config.training_scope}`",
            f"- Evaluation outcome scope: `{self.config.evaluation_scope}`",
            f"- Local split seeds: `{', '.join(map(str, self.config.seeds))}`",
            "- Aggregation: equal weight per subject–benchmark pair and seed",
            "",
            "| " + " | ".join(label for _, label in columns) + " |",
            "|" + "|".join(["---"] + ["---:"] * (len(columns) - 1)) + "|",
        ]
        for _, row in self.aggregate.iterrows():
            values = []
            for key, _ in columns:
                value = row[key]
                values.append(str(value) if key == "baseline" else f"{float(value):.6f}")
            lines.append("| " + " | ".join(values) + " |")
        lines.extend(
            [
                "",
                "The official server uses a private persistent split salt. These deterministic "
                "local seeds reproduce the documented protocol, not the server's exact draw.",
                "",
            ]
        )
        return "\n".join(lines)


def _aggregate_results(budget_metrics: pd.DataFrame, pair_alc: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for baseline, pairs in pair_alc.groupby("baseline", sort=False):
        row: dict[str, object] = {
            "baseline": baseline,
            "mean_brier_alc": float(pairs["brier_alc"].mean()),
            "std_brier_alc_across_pair_seeds": float(pairs["brier_alc"].std(ddof=0)),
            "mean_ece_alc": float(pairs["ece_alc"].mean()),
            "pair_seed_curves": int(len(pairs)),
            "subject_benchmark_pairs": int(
                pairs[["benchmark_id", "subject_id"]].drop_duplicates().shape[0]
            ),
            "folds": int(pairs["fold_benchmark"].nunique()),
            "seeds": int(pairs["seed"].nunique()),
        }
        baseline_budgets = budget_metrics[budget_metrics["baseline"].eq(baseline)]
        for budget in BUDGETS:
            values = baseline_budgets.loc[baseline_budgets["budget"].eq(budget), "brier"]
            row[f"mean_brier_budget_{budget}"] = float(values.mean())
        rows.append(row)
    return pd.DataFrame(rows).sort_values("mean_brier_alc").reset_index(drop=True)


def run_sanity_experiments(
    dataset: CanonicalDataset,
    config: ExperimentConfig = ExperimentConfig(),
) -> ExperimentResults:
    """Run benchmark-held-out evaluation for all configured baselines."""

    if not config.seeds:
        raise ValueError("At least one seed is required")
    evaluation_universe = dataset.select(outcome_scope=config.evaluation_scope)
    heldout_benchmarks = evaluation_universe.benchmark_ids
    if not heldout_benchmarks:
        raise ValueError("No benchmarks remain in the requested evaluation scope")

    all_budget: list[pd.DataFrame] = []
    all_pairs: list[pd.DataFrame] = []
    for heldout in heldout_benchmarks:
        training_ids = [value for value in dataset.benchmark_ids if value != heldout]
        training = dataset.select(
            benchmark_ids=training_ids, outcome_scope=config.training_scope
        )
        evaluation = dataset.select(
            benchmark_ids=[heldout], outcome_scope=config.evaluation_scope
        )
        fitted = [baseline.fit(training) for baseline in make_baselines(config.baselines)]
        for seed in config.seeds:
            protocols = build_protocols(
                evaluation,
                seed=seed,
                min_items=config.min_items,
                max_labels=config.max_labels,
            )
            if not protocols:
                continue
            for baseline in fitted:
                budget, pairs = evaluate_baseline(
                    baseline, protocols, fold_benchmark=heldout
                )
                all_budget.append(budget)
                all_pairs.append(pairs)

    if not all_budget or not all_pairs:
        raise ValueError("No eligible subject–benchmark pairs were evaluated")
    budget_metrics = pd.concat(all_budget, ignore_index=True)
    pair_alc = pd.concat(all_pairs, ignore_index=True)
    aggregate = _aggregate_results(budget_metrics, pair_alc)
    return ExperimentResults(budget_metrics, pair_alc, aggregate, config, dict(dataset.stats))
