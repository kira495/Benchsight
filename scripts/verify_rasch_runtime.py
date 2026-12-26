#!/usr/bin/env python3
"""Check saved outer artifacts against exported predictions through public APIs.

This command requires completed artifacts and never fits a missing model. It
reconstructs the exact heldout/acquisition protocol from the public database.
The encoder, if selected, is loaded with local-files-only inference.
"""
import argparse
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from time import perf_counter

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from benchsight.calibration import AffineCalibration
from benchsight.data import ITEM_FIELDS, SUBJECT_FIELDS, load_measurement_db
from benchsight.features import FeatureConfig
from benchsight.rasch_study import Candidate, RaschStudy, StudyConfig, write_json
from benchsight.semantic import SemanticConfig


def runtime_input(record):
    return [{k: record[k] for k in SUBJECT_FIELDS}, {k: record[k] for k in ITEM_FIELDS}]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, default=ROOT/'artifacts/results/rasch-v2')
    parser.add_argument('--data-root', type=Path, default=ROOT/'data/measurement-db')
    parser.add_argument('--stage', choices=('all', 'tune', 'adapt', 'semantic'), default='all')
    parser.add_argument('--benchmark', help='Explicit partial audit of one held-out benchmark')
    args = parser.parse_args()
    root = args.study
    manifest = json.loads((root/'manifest.json').read_text())
    cfg = dict(manifest['config'])
    features = dict(cfg.pop('features'))
    if features.get('semantic'):
        features['semantic'] = SemanticConfig(**features['semantic'])
    config = StudyConfig(**cfg, features=FeatureConfig(**features))
    with threadpool_limits(limits=1):
        data = load_measurement_db(args.data_root)
        study = RaschStudy(data, root, config, resume=True, progress=lambda _: None)
        checks = []
        benchmarks = (args.benchmark,) if args.benchmark else study.categorical
        if not set(benchmarks) <= set(study.categorical):
            raise ValueError('Unknown categorical benchmark')
        stages = ('tune', 'adapt', 'semantic') if args.stage == 'all' else (args.stage,)
        for stage in stages:
            for heldout in benchmarks:
                directory = root/'evaluations'/f'selected_{stage}'/heldout
                evaluation = json.loads((directory/'configuration.json').read_text())
                candidate = Candidate.from_dict(evaluation['candidate'])
                ids = study.training_ids(evaluation['training_ids'], candidate)
                model_path = root/'cache/models'/f'{study.key(ids, candidate, "model")}.joblib'
                assert model_path.exists(), f'Missing fitted model: {model_path}'
                model = joblib.load(model_path)
                assert tuple(model.study_training_ids_) == ids and heldout not in ids
                if candidate.calibration == 'affine':
                    cal_path = root/'cache/calibration'/f'{study.key(ids, candidate, "affine-calibration")}.json'
                    model.calibration_ = AffineCalibration(**json.loads(cal_path.read_text())['calibration'])
                model.config = replace(model.config, prior_sd=candidate.prior_sd, adaptation_method=candidate.adaptation)
                expected = pd.read_parquet(directory/'predictions.parquet')
                protocols = study.protocols(heldout)
                chosen = [protocols[0], max(protocols, key=lambda p: max(len(r['item_content']) for r in p['protocol'].evaluation_inputs))]
                maximum_error = 0.
                checked = 0
                start = perf_counter()
                for prepared in chosen:
                    protocol = prepared['protocol']
                    longest = max(protocol.evaluation_inputs, key=lambda r: len(r['item_content']))
                    targets = [protocol.evaluation_inputs[0], longest]
                    for budget in (0, 1, 31):
                        labels = list(protocol.acquisition_labels[:budget])
                        batch = model.predict_many(targets, labels)
                        visible_labels = [[runtime_input(a.input), a.outcome] for a in labels]
                        for target, probability in zip(targets, batch, strict=True):
                            public_probability = model.predict_input(runtime_input(target), labeled=visible_labels)
                            rows = expected[expected.subject_id.eq(protocol.subject_id) & expected.seed.eq(protocol.seed)
                                            & expected.budget.eq(budget) & expected.input_id.eq(target['input_id'])]
                            assert len(rows) == 1
                            error = max(abs(public_probability-probability), abs(probability-float(rows.iloc[0].probability)))
                            maximum_error = max(maximum_error, error)
                            assert error < 1e-6, f'Runtime/study disagreement: {stage}/{heldout}/{budget}: {error}'
                            checked += 1
                checks.append({'stage': stage, 'heldout': heldout, 'predictions_checked': checked,
                               'maximum_absolute_error': maximum_error, 'seconds': perf_counter()-start})
                print(f'{stage}/{heldout}: {checked} public-API checks passed; max error={maximum_error:.3g}', flush=True)
        if args.stage != 'all' or args.benchmark:
            result = {'verified': True, 'scope': 'partial outer runtime audit; final model not checked',
                      'network_mode': 'offline; local-files-only encoder', 'outer_runtime_checks': checks}
            write_json(root/f'runtime_verification_{args.stage}_{args.benchmark or "all_benchmarks"}.json', result)
            print(json.dumps(result, indent=2))
            return
        final_manifest = json.loads((root/'final_model_manifest.json').read_text())
        final_path = root/'final_model.joblib'
        assert hashlib.sha256(final_path.read_bytes()).hexdigest() == final_manifest['artifact_sha256']
        model = joblib.load(final_path)
        longest = data.inputs.loc[data.inputs.item_content.str.len().idxmax()].to_dict()
        start = perf_counter()
        long_prediction = model.predict_input(runtime_input(longest), labeled=None)
        seconds = perf_counter()-start
        unseen = runtime_input(longest)
        unseen[0] = {k: '' for k in SUBJECT_FIELDS}
        unseen[0]['normalized_name'] = 'Unseen-runtime-sanity-subject'
        unseen[1] = dict(unseen[1], benchmark_id='unseen-runtime-sanity-benchmark')
        unseen[1]['item_content'] = 'Implement an incremental UTF-8 decoder and test byte sequences split across arbitrary buffer boundaries.'
        fresh_semantic_cache = False
        if 'item_semantic' in model.groups:
            temporary_root = ROOT/'artifacts/tmp'
            temporary_root.mkdir(parents=True, exist_ok=True)
            cache = tempfile.mkdtemp(prefix='runtime-encoder-', dir=temporary_root)
            block = model.features.blocks['item_semantic']
            block.config = replace(block.config, cache_path=cache)
            fresh_semantic_cache = True
        unseen_start = perf_counter()
        unseen_prediction = model.predict_input(unseen, labeled=None)
        unseen_seconds = perf_counter()-unseen_start
        assert np.isfinite([long_prediction, unseen_prediction]).all()
        assert 0 <= long_prediction <= 1 and 0 <= unseen_prediction <= 1
        result = {'verified': True, 'network_mode': 'offline; local-files-only encoder',
                  'outer_runtime_checks': checks, 'final_model': {'longest_item_characters': len(longest['item_content']),
                  'longest_item_prediction': long_prediction, 'longest_item_call_seconds': seconds,
                  'longest_item_cache_policy': 'existing embedding cache permitted',
                  'unseen_subject_prediction': unseen_prediction,
                  'unseen_item_characters': len(unseen[1]['item_content']),
                  'unseen_item_call_seconds': unseen_seconds,
                  'unseen_item_used_fresh_semantic_cache': fresh_semantic_cache}}
        write_json(root/'runtime_verification.json', result)
        print(json.dumps(result['final_model'], indent=2))


if __name__ == '__main__':
    main()
