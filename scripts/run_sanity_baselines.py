#!/usr/bin/env python3
"""Run leave-one-benchmark-out sanity baselines on Measurement DB."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from benchsight.baselines import BASELINE_FACTORIES
from benchsight.data import load_measurement_db
from benchsight.experiments import ExperimentConfig, run_sanity_experiments


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root", type=Path, default=ROOT / "data" / "measurement-db"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "artifacts" / "results" / "sanity-baselines",
    )
    parser.add_argument(
        "--evaluation-scope",
        choices=("categorical", "binary", "all"),
        default="categorical",
        help="Outcomes used for held-out evaluation; categorical is competition-like.",
    )
    parser.add_argument(
        "--training-scope",
        choices=("categorical", "binary", "all"),
        default="all",
        help="Training outcomes; all retains fractional Measurement DB supervision.",
    )
    parser.add_argument(
        "--seeds", default="0", help="Comma-separated deterministic local split seeds."
    )
    parser.add_argument(
        "--baselines",
        default=",".join(BASELINE_FACTORIES),
        help="Comma-separated baseline names.",
    )
    parser.add_argument("--min-items", type=int, default=80)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    seeds = tuple(int(value) for value in args.seeds.split(",") if value.strip())
    baselines = tuple(value.strip() for value in args.baselines.split(",") if value.strip())
    dataset = load_measurement_db(args.data_root)
    config = ExperimentConfig(
        evaluation_scope=args.evaluation_scope,
        training_scope=args.training_scope,
        seeds=seeds,
        min_items=args.min_items,
        baselines=baselines,
    )
    results = run_sanity_experiments(dataset, config)
    results.write(args.output_dir)
    print(
        f"Loaded {dataset.stats['responses']:,} valid responses across "
        f"{dataset.stats['benchmarks']} benchmarks."
    )
    print(results.aggregate.to_string(index=False))
    print(f"Wrote experiment artifacts to {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
