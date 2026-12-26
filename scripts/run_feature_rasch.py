#!/usr/bin/env python3
"""Train feature Rasch and run refitted group ablations on held-out benchmarks."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from threadpoolctl import threadpool_limits

from benchsight.data import load_measurement_db
from benchsight.features import FEATURE_GROUPS, FeatureConfig
from benchsight.rasch import RaschConfig
from benchsight.rasch_experiments import RaschExperimentConfig, run_feature_rasch_experiments, save_full_model


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/measurement-db")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts/results/feature-rasch")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--groups", default=",".join(FEATURE_GROUPS))
    parser.add_argument("--training-scope", choices=("all", "categorical", "binary"), default="all")
    parser.add_argument("--evaluation-scope", choices=("all", "categorical", "binary"), default="categorical")
    parser.add_argument("--l2", type=float, default=0.001)
    parser.add_argument("--prior-sd", type=float, default=1.0)
    parser.add_argument("--max-iter", type=int, default=300)
    parser.add_argument("--max-text-chars", type=int, default=8192)
    parser.add_argument("--no-ablations", action="store_true")
    parser.add_argument("--no-final-fit", action="store_true")
    args = parser.parse_args()
    config = RaschExperimentConfig(
        seeds=tuple(int(value) for value in args.seeds.split(",") if value.strip()),
        groups=tuple(value.strip() for value in args.groups.split(",") if value.strip()),
        training_scope=args.training_scope, evaluation_scope=args.evaluation_scope,
        ablations=not args.no_ablations,
        rasch=RaschConfig(l2=args.l2, prior_sd=args.prior_sd, max_iter=args.max_iter),
        features=FeatureConfig(max_text_chars=args.max_text_chars),
    )
    # Small sparse products otherwise pay a large multithreaded BLAS overhead.
    with threadpool_limits(limits=1):
        print("Loading Measurement DB", flush=True)
        dataset = load_measurement_db(args.data_root)
        print(f"Loaded {dataset.stats['responses']:,} responses", flush=True)
        results = run_feature_rasch_experiments(dataset, config, args.output_dir, progress=lambda message: print(message, flush=True))
        print(results.aggregate[["baseline", "mean_brier_alc", "mean_brier_budget_0"]].to_string(index=False), flush=True)
        if not args.no_final_fit:
            print("Fitting full-feature artifact on all public training data", flush=True)
            model = save_full_model(dataset, config, args.output_dir)
            print(f"Final fit converged: {model.fit_diagnostics_['converged']}", flush=True)
    print(f"Artifacts: {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
