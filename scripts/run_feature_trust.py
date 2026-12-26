#!/usr/bin/env python3
"""Run the controlled subject-function and item-trust development study."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))

from threadpoolctl import threadpool_limits
from benchsight.data import load_measurement_db
from benchsight.feature_trust import FeatureTrustStudy
from benchsight.features import FeatureConfig
from benchsight.rasch_study import StudyConfig
from benchsight.semantic import SemanticConfig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT/"data/measurement-db")
    parser.add_argument("--output-dir", type=Path, default=ROOT/"artifacts/results/feature-trust-a")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    manifest = json.loads((ROOT/"artifacts/models/multilingual-e5-small/encoder_manifest.json").read_text())
    semantic = SemanticConfig(**{k: manifest[k] for k in SemanticConfig.__dataclass_fields__})
    config = StudyConfig(features=FeatureConfig(semantic=semantic))
    with threadpool_limits(limits=1):
        print("Loading Measurement DB", flush=True)
        dataset = load_measurement_db(args.data_root)
        study = FeatureTrustStudy(dataset, args.output_dir, config, resume=args.resume,
                                  progress=lambda message: print(message, flush=True))
        study.run_controlled()
    print(f"Stage A results: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
