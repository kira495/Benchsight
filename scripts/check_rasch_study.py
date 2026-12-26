#!/usr/bin/env python3
"""Audit saved Rasch diagnostics against the original response-row evaluator.

Controls must match to floating-point precision. Refitted Rasch comparisons
allow explicitly reported optimizer tolerance, never silently round to equality.
"""
import argparse
from dataclasses import asdict, replace
import hashlib
import itertools
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
import numpy as np
import pandas as pd
import joblib
from benchsight.rasch_study import Candidate, choose, digest, write_json
from benchsight.metrics import BUDGETS, brier_alc


def check_group_ablations(root, manifest):
    """Require a matched, independently fitted removal of every selected group."""
    root = Path(root)
    categorical = {p.name for p in (root/'evaluations/fixed_categorical_metadata_True').iterdir() if p.is_dir()}
    fitted = {}
    for path in (root/'cache/models').glob('*.json'):
        value = json.loads(path.read_text())
        signature = (tuple(sorted(value['training_ids'])), digest(value['candidate']))
        fitted.setdefault(signature, []).append((path, value))
    pair_keys = ['fold_benchmark', 'benchmark_id', 'subject_id', 'seed']
    budget_keys = pair_keys+['budget']
    checked = []
    for directory in sorted((root/'evaluations/selected_semantic').iterdir()):
        if not directory.is_dir():
            continue
        selected = json.loads((directory/'configuration.json').read_text())
        candidate = Candidate.from_dict(selected['candidate'])
        reference = pd.read_parquet(directory/'budgets.parquet').set_index(budget_keys).sort_index()
        assert reference.index.is_unique
        assert set(reference.index.get_level_values('seed')) == set(manifest['config']['seeds'])
        for _, curve in reference.reset_index().groupby(pair_keys):
            assert set(curve.budget) == set(BUDGETS)
        for group in candidate.groups():
            removal_dir = root/'evaluations'/f'selected_without_{group}'/directory.name
            assert (removal_dir/'configuration.json').exists(), f'Missing grouped removal: {directory.name}/{group}'
            removal = json.loads((removal_dir/'configuration.json').read_text())
            expected = replace(candidate, removed=(group,))
            assert Candidate.from_dict(removal['candidate']) == expected
            assert removal['training_ids'] == selected['training_ids']
            actual = pd.read_parquet(removal_dir/'budgets.parquet').set_index(budget_keys).sort_index()
            assert actual.index.equals(reference.index), f'Unmatched ablation curves: {directory.name}/{group}'
            assert actual.labels_acquired.equals(reference.labels_acquired)
            assert np.isfinite(actual.brier).all()
            assert np.allclose(actual.brier, actual.decomposition_brier, atol=1e-12, rtol=0)
            pairs = pd.read_parquet(removal_dir/'pairs.parquet').set_index(pair_keys).sort_index()
            recomputed = actual.reset_index().groupby(pair_keys).apply(
                lambda curve: brier_alc(dict(zip(curve.budget, curve.brier))), include_groups=False)
            assert pairs.index.is_unique and pairs.index.equals(recomputed.index)
            assert np.allclose(pairs.brier_alc, recomputed, atol=1e-12, rtol=0)
            # The group's fitted cache must have its own removal configuration,
            # not just predictions produced by zeroing selected-model weights.
            expected_ids = set(selected['training_ids'])
            if expected.scope == 'categorical':
                expected_ids &= categorical
            exact_matches = fitted.get((tuple(sorted(expected_ids)), digest(expected.backbone())), [])
            assert exact_matches, f'Missing refitted ablation model: {directory.name}/{group}'
            for path, fit in exact_matches:
                assert path.with_suffix('.joblib').exists()
                assert fit['fit']['converged']
                assert fit['source'] == digest(manifest['source'])
                assert fit['training_data'] == {b: manifest['data'][b] for b in fit['training_ids']}
            checked.append({'benchmark': directory.name, 'removed_group': group, 'curves': len(pairs)})
    assert checked, 'No grouped removals checked'
    return checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, default=ROOT/'artifacts/results/rasch-v2')
    parser.add_argument('--reference', type=Path, default=ROOT/'artifacts/results/feature-rasch')
    parser.add_argument('--require-complete', action='store_true')
    args = parser.parse_args()
    reference = pd.read_csv(args.reference/'budget_metrics.csv')
    reference_pairs = pd.read_csv(args.reference/'pair_alc.csv')
    mapping = {'constant_0_5': 'constant_0_5', 'random_acquisition_beta_binomial': 'random_acquisition_beta_binomial',
               'fixed_all_metadata_True': 'feature_rasch', 'fixed_all_metadata_False': 'rasch_without_item_metadata'}
    keys = ['fold_benchmark', 'subject_id', 'seed', 'budget']
    checks = []
    for name, old in mapping.items():
        paths = sorted((args.study/'evaluations'/name).glob('*/budgets.parquet'))
        assert len(paths) == 4, f'Missing diagnostic folds for {name}'
        frame = pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)
        matched = frame.merge(reference[reference.baseline.eq(old)], on=keys, suffixes=('_new', '_old'), validate='one_to_one')
        assert len(matched) == len(frame) == len(reference[reference.baseline.eq(old)])
        maximum = float((matched.brier_new-matched.brier_old).abs().max())
        pairs = pd.concat([pd.read_parquet(p.with_name('pairs.parquet')) for p in paths])
        alc_difference = float(pairs.brier_alc.mean()-reference_pairs.loc[reference_pairs.baseline.eq(old), 'brier_alc'].mean())
        assert np.allclose(frame.brier, frame.decomposition_brier, atol=1e-12, rtol=0)
        if name.startswith('fixed_'):
            assert abs(alc_difference) < .0001, f'Refit drift requires investigation: {name}'
        else:
            assert maximum < 1e-12, f'Control scoring regression: {name}'
        checks.append({'model': name, 'rows': len(frame), 'maximum_pair_budget_brier_difference': maximum,
                       'aggregate_alc_difference': alc_difference, 'comparison': 'optimizer-tolerance refit' if name.startswith('fixed_') else 'exact control'})
    manifest = json.loads((args.study/'manifest.json').read_text())
    for name, expected in manifest['source'].items():
        assert hashlib.sha256((ROOT/'src/benchsight'/name).read_bytes()).hexdigest() == expected, f'Source changed: {name}'
    artifact = args.study/'final_model_manifest.json'
    if args.require_complete:
        assert artifact.exists(), 'Final all-data selection/fit is missing'
        final = json.loads(artifact.read_text())
        assert hashlib.sha256((args.study/'final_model.joblib').read_bytes()).hexdigest() == final['artifact_sha256']
        aggregate = pd.read_csv(args.study/'aggregate.csv').set_index('model')
        for stage in ('tune', 'adapt', 'semantic'):
            selected = aggregate.loc[f'selected_{stage}']
            assert selected.folds == 4 and selected.curves == 420
        # Independently enumerate the predeclared tuning grid: no quietly
        # shortened search, missing prior strengths, or omitted data conditions.
        cfg = manifest['config']
        expected = set()
        for scope, metadata, l2, multiplier, calibration, prior in itertools.product(
            ('all', 'categorical'), (True, False), cfg['l2_values'], cfg['multipliers'], cfg['calibrations'], cfg['priors']
        ):
            expected.add(digest(asdict(Candidate(scope, metadata, l2, multiplier, calibration, prior))))
        semantic_paths = list((args.study/'selections').glob('*/semantic.json'))
        assert len(semantic_paths) == 5
        all_ids = set(manifest['data'])
        categorical = set(reference.fold_benchmark)
        parent_sets = []
        for path in semantic_paths:
            semantic = json.loads(path.read_text())
            tuning = json.loads(path.with_name('tune.json').read_text())
            adaptation = json.loads(path.with_name('adapt.json').read_text())
            parent = set(tuning['parent_ids'])
            parent_sets.append(parent)
            missing = all_ids-parent
            if missing:
                assert len(missing) == 1
                heldout = next(iter(missing))
                reference_budgets = pd.read_parquet(args.study/'evaluations/fixed_all_metadata_True'/heldout/'budgets.parquet')
                for name, stage_result in (('tune', tuning), ('adapt', adaptation), ('semantic', semantic)):
                    directory = args.study/'evaluations'/f'selected_{name}'/heldout
                    exported = json.loads((directory/'configuration.json').read_text())
                    assert exported['candidate'] == stage_result['selected']['candidate']
                    assert set(exported['training_ids']) == parent
                    actual_budgets = pd.read_parquet(directory/'budgets.parquet')
                    expected_index = reference_budgets.set_index(keys).sort_index().index
                    actual_index = actual_budgets.set_index(keys).sort_index().index
                    assert actual_index.is_unique and actual_index.equals(expected_index)
            assert {digest(s['candidate']) for s in tuning['candidates']} == expected
            assert len(tuning['candidates']) == len(expected)
            for scope, metadata in itertools.product(('all', 'categorical'), (True, False)):
                assert any(s['valid'] and s['candidate']['scope'] == scope and s['candidate']['metadata'] == metadata
                           for s in tuning['candidates']), f'No valid tuning candidate for {scope}/metadata={metadata}'
            for stage in (tuning, adaptation, semantic):
                assert choose(stage['candidates'], cfg['tie_tolerance']) == stage['selected']
                for score in stage['candidates']:
                    assert set(score['parent_ids']) == parent
                    if score['valid']:
                        assert set(score['folds']) == parent & categorical
                        curves = sum(f['curves'] for f in score['folds'].values())
                        computed = sum(f['alc']*f['curves'] for f in score['folds'].values())/curves
                        assert abs(score['alc']-computed) < 1e-12
                    else:
                        assert score.get('failure')
            expected_adaptation = set()
            for finalist in tuning['top']:
                base = Candidate.from_dict(finalist['candidate'])
                for prior, method in itertools.product(cfg['priors'], ('map', 'posterior')):
                    expected_adaptation.add(digest(asdict(replace(base, prior_sd=prior, adaptation=method))))
            assert len(tuning['top']) == 3
            assert {digest(s['candidate']) for s in adaptation['candidates']} == expected_adaptation
            for method in ('map', 'posterior'):
                assert any(s['valid'] and s['candidate']['adaptation'] == method for s in adaptation['candidates']), f'No valid {method} adaptation comparison'
            gains = [f['b31_gain'] for f in adaptation['selected']['folds'].values()]
            triggered = not (np.mean(gains) >= .001 and sum(g > 0 for g in gains)*2 >= len(gains))
            assert semantic['gate']['triggered'] == triggered
            expected_semantic = {digest(adaptation['selected']['candidate'])}
            if triggered:
                base = Candidate.from_dict(adaptation['selected']['candidate'])
                for representation, l2, calibration, prior in itertools.product(
                    ('plus_semantic', 'semantic'), cfg['l2_values'], cfg['calibrations'], cfg['priors']
                ):
                    expected_semantic.add(digest(asdict(replace(base, representation=representation, l2=l2, calibration=calibration, prior_sd=prior))))
            assert {digest(s['candidate']) for s in semantic['candidates']} == expected_semantic
            if triggered:
                for representation in ('plus_semantic', 'semantic'):
                    assert any(s['valid'] and s['candidate']['representation'] == representation for s in semantic['candidates']), f'No valid {representation} experiment'
        assert {frozenset(p) for p in parent_sets} == {frozenset(all_ids)} | {frozenset(all_ids-{b}) for b in categorical}
        for path in (args.study/'cache/calibration').glob('*.json'):
            calibration = json.loads(path.read_text())
            allowed = set(calibration['training_data'])
            assert {f['heldout'] for f in calibration['crossfits']} == allowed & categorical
            for fold in calibration['crossfits']:
                assert set(fold['training_ids']) == allowed-{fold['heldout']}
        for path in (args.study/'cache/models').glob('*.json'):
            model = json.loads(path.read_text())
            assert model['fit']['converged']
            assert set(model['training_ids']) == set(model['training_data'])
            if model['candidate']['scope'] == 'categorical':
                assert set(model['training_ids']) <= categorical
        # Recompute exported selected-model Brier directly from sufficient
        # statistics for every pair/seed/budget, not just aggregate summaries.
        for directory in (args.study/'evaluations').glob('selected_*/*'):
            if directory.parent.name.startswith('selected_without_'):
                continue
            predictions = pd.read_parquet(directory/'predictions.parquet')
            assert 'item_content' not in predictions
            assert np.isfinite(predictions.probability).all()
            assert predictions.probability.between(0, 1).all()
            predictions['weighted_error'] = predictions.response_count*(predictions.response_variance+(predictions.probability-predictions.response_mean)**2)
            grouped = predictions.groupby(keys).agg(error=('weighted_error', 'sum'), count=('response_count', 'sum'))
            actual = pd.read_parquet(directory/'budgets.parquet').set_index(keys)
            assert np.allclose((grouped.error/grouped['count']).reindex(actual.index), actual.brier, atol=1e-12, rtol=0)
        ablations = check_group_ablations(args.study, manifest)
        final_selection = next(json.loads(path.read_text())['selected'] for path in semantic_paths
                               if set(json.loads(path.read_text())['selected']['parent_ids']) == all_ids)
        assert final['selection'] == final_selection
        for key in ('source', 'config', 'data', 'revision'):
            assert final[key] == manifest[key]
        model = joblib.load(args.study/'final_model.joblib')
        candidate = Candidate.from_dict(final_selection['candidate'])
        assert tuple(model.groups) == candidate.groups()
        assert model.config.prior_sd == candidate.prior_sd
        assert model.config.adaptation_method == candidate.adaptation
        assert model.config.l2 == candidate.l2
        assert set(model.study_training_ids_) == (categorical if candidate.scope == 'categorical' else all_ids)
        assert model.fit_diagnostics_['converged']
    result = {'diagnostics_verified': True, 'complete_artifacts_checked': args.require_complete, 'comparisons': checks}
    if args.require_complete:
        result['grouped_removals_checked'] = ablations
    write_json(args.study/'verification.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
