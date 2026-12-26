#!/usr/bin/env python3
"""Run item-group generalization and separate item-penalty diagnostics."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from threadpoolctl import threadpool_limits
from benchsight.data import load_measurement_db
from benchsight.features import FeatureConfig
from benchsight.item_signal import ItemSignalStudy
from benchsight.semantic import SemanticConfig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/measurement-db")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts/results/item-signal-c")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "artifacts/models/multilingual-e5-small/encoder_manifest.json").read_text())
    semantic = SemanticConfig(**{k: manifest[k] for k in SemanticConfig.__dataclass_fields__})
    with threadpool_limits(limits=1):
        print("Loading Measurement DB", flush=True)
        study = ItemSignalStudy(load_measurement_db(args.data_root), args.output_dir,
                                FeatureConfig(semantic=semantic), resume=args.resume,
                                progress=lambda text: print(text, flush=True))
        study.run()
    print(f"Completed diagnostic: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
