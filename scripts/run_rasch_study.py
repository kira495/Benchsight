#!/usr/bin/env python3
"""Run the five-stage nested feature Rasch study with compatible checkpoints."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))

from threadpoolctl import threadpool_limits
from benchsight.data import load_measurement_db
from benchsight.features import FeatureConfig
from benchsight.rasch_study import RaschStudy, StudyConfig
from benchsight.semantic import SemanticConfig, prepare_encoder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=ROOT/'data/measurement-db')
    parser.add_argument('--output-dir', type=Path, default=ROOT/'artifacts/results/rasch-v2')
    parser.add_argument('--stage', choices=('diagnostics', 'measurements', 'tune', 'adapt', 'semantic', 'all'), default='all')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--predictions', action='store_true', help='Export distinct-input predictions without raw text')
    parser.add_argument('--seeds', default='0,1,2')
    parser.add_argument('--prepare-encoder', action='store_true')
    parser.add_argument('--encoder-path', type=Path, default=ROOT/'artifacts/models/multilingual-e5-small')
    args = parser.parse_args()
    if args.prepare_encoder:
        prepare_encoder(args.encoder_path, ROOT/'artifacts/cache/semantic')
        print(f'Prepared {args.encoder_path}', flush=True)
        return
    semantic = None
    manifest_path = args.encoder_path/'encoder_manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        semantic = SemanticConfig(**{k: manifest[k] for k in SemanticConfig.__dataclass_fields__})
    config = StudyConfig(seeds=tuple(int(s) for s in args.seeds.split(',')), features=FeatureConfig(semantic=semantic))
    with threadpool_limits(limits=1):
        print('Loading Measurement DB', flush=True)
        data = load_measurement_db(args.data_root)
        study = RaschStudy(data, args.output_dir, config, resume=args.resume, progress=lambda message: print(message, flush=True))
        if args.stage in ('diagnostics', 'measurements', 'all'):
            study.fixed(measurements=args.stage != 'diagnostics', predictions=args.predictions)
        if args.stage in ('tune', 'adapt', 'semantic', 'all'):
            for stage in ('tune', 'adapt', 'semantic') if args.stage == 'all' else (args.stage,):
                study.nested(stage, predictions=args.predictions)
    print(f'Results: {args.output_dir}', flush=True)


if __name__ == '__main__':
    main()
