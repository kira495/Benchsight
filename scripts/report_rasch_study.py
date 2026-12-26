#!/usr/bin/env python3
"""Summarize matched group removals and nested decisions from saved study data."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
import pandas as pd
import numpy as np
from benchsight.rasch_study import write_json


def matched_adaptation_rows(root, all_ids):
    """Compare methods with backbone, calibration and prior held identical.

    These are inner-validation comparisons, not additional outer estimates.
    Keep invalid comparisons explicit rather than silently dropping failures.
    """
    rows = []
    for path in sorted((root/'selections').glob('*/adapt.json')):
        result = json.loads(path.read_text())
        heldout = sorted(set(all_ids)-set(result['parent_ids']))
        selected = dict(result['selected']['candidate'])
        selected.pop('adaptation')
        matched = {}
        for score in result['candidates']:
            candidate = dict(score['candidate'])
            method = candidate.pop('adaptation')
            key = json.dumps(candidate, sort_keys=True)
            methods = matched.setdefault(key, {})
            assert method not in methods, 'Duplicate matched adaptation candidate'
            methods[method] = score
        for key, methods in matched.items():
            assert set(methods) == {'map', 'posterior'}, 'Unpaired adaptation comparison'
            candidate = json.loads(key)
            row = {'heldout': ','.join(heldout) if heldout else 'final_public_fit',
                   'scope_of_scores': 'inner validation only',
                   'selected_backbone_calibration_prior': candidate == selected, **candidate}
            for method, score in methods.items():
                row[f'{method}_valid'] = score['valid']
                row[f'{method}_inner_alc'] = score.get('alc')
                row[f'{method}_failure'] = score.get('failure')
            valid = all(score['valid'] for score in methods.values())
            row['posterior_minus_map_inner_alc'] = methods['posterior']['alc']-methods['map']['alc'] if valid else None
            rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, default=ROOT/'artifacts/results/rasch-v2')
    args = parser.parse_args()
    root = args.study
    pairs = pd.read_parquet(root/'pair_alc.parquet')
    keys = ['fold_benchmark', 'benchmark_id', 'subject_id', 'seed']
    selected = pairs[pairs.model.eq('selected_semantic')]
    matched_rows = []
    for model, removed in pairs[pairs.model.str.startswith('selected_without_')].groupby('model'):
        matched = removed.merge(selected, on=keys, suffixes=('_removed', '_selected'), validate='one_to_one')
        matched['delta_alc'] = matched.brier_alc_removed-matched.brier_alc_selected
        matched['removed_group'] = model.removeprefix('selected_without_')
        matched_rows.append(matched[keys+['removed_group', 'delta_alc']])
    if matched_rows:
        matched = pd.concat(matched_rows, ignore_index=True)
        matched.to_parquet(root/'matched_group_deltas.parquet', index=False)
        group_summary = matched.groupby('removed_group').agg(delta_alc=('delta_alc', 'mean'), curves=('delta_alc', 'size'), folds=('fold_benchmark', 'nunique'))
        group_summary.to_csv(root/'group_ablations.csv')
        matched.groupby(['removed_group', 'fold_benchmark']).delta_alc.mean().to_csv(root/'group_ablations_by_benchmark.csv')
    decisions = []
    all_ids = set(json.loads((root/'manifest.json').read_text())['data'])
    for path in sorted((root/'selections').glob('*/*.json')):
        if path.stem not in ('tune', 'adapt', 'semantic'):
            continue
        value = json.loads(path.read_text())
        chosen = value['selected']
        parent = set(chosen['parent_ids'])
        missing = sorted(all_ids-parent)
        decisions.append({'heldout': ','.join(missing) if missing else 'final_public_fit',
                          'stage': path.stem, 'inner_alc': chosen['alc'],
                          'candidates': len(value['candidates']),
                          'invalid_candidates': sum(not s['valid'] for s in value['candidates']),
                          'semantic_triggered': value.get('gate', {}).get('triggered'),
                          **chosen['candidate']})
    if decisions:
        pd.DataFrame(decisions).to_csv(root/'selected_configurations.csv', index=False)
    adaptation = matched_adaptation_rows(root, all_ids)
    if adaptation:
        pd.DataFrame(adaptation).to_csv(root/'matched_adaptation_comparisons.csv', index=False)
    scores = [json.loads(path.read_text()) for path in (root/'cache/scores').glob('*.json')]
    failures = [s for s in scores if not s['valid']]
    write_json(root/'candidate_failures.json', failures)
    aggregate = pd.read_csv(root/'aggregate.csv').set_index('model')
    report = {'candidate_scores_cached': len(scores), 'invalid_candidates': len(failures),
              'selected_outer_complete': 'selected_semantic' in aggregate.index and int(aggregate.loc['selected_semantic', 'folds']) == 4}
    if report['selected_outer_complete']:
        improvement = float(aggregate.loc['random_acquisition_beta_binomial', 'alc']-aggregate.loc['selected_semantic', 'alc'])
        report.update(improvement_over_beta=improvement,
                      recommended='selected Rasch procedure (development evidence)' if improvement > 0 else 'Beta-binomial baseline')
        beta = pairs[pairs.model.eq('random_acquisition_beta_binomial')]
        comparison = selected.merge(beta, on=keys, suffixes=('_selected', '_beta'), validate='one_to_one')
        comparison['improvement'] = comparison.brier_alc_beta-comparison.brier_alc_selected
        per_pair = comparison.groupby(['fold_benchmark', 'subject_id'], as_index=False).improvement.mean()
        per_fold = per_pair.groupby('fold_benchmark').agg(improvement=('improvement', 'mean'), pairs=('improvement', 'size'))
        per_fold.to_csv(root/'improvement_over_beta_by_benchmark.csv')
        comparison.groupby('seed').improvement.mean().to_csv(root/'improvement_over_beta_by_seed.csv')
        report.update(benchmarks_improved=int((per_fold.improvement > 0).sum()),
                      benchmark_balanced_improvement=float(per_fold.improvement.mean()),
                      pair_fraction_improved=float((per_pair.improvement > 0).mean()),
                      leave_one_benchmark_out_improvements={str(b): float(per_pair.loc[per_pair.fold_benchmark.ne(b), 'improvement'].mean()) for b in per_fold.index})
        # Resample pairs, not individual responses or seeds. This describes
        # within-domain pair uncertainty, not transfer to a new fifth domain.
        rng = np.random.default_rng(0)
        samples = []
        for _ in range(2000):
            values = [rng.choice(group.improvement.to_numpy(), size=len(group), replace=True)
                      for _, group in per_pair.groupby('fold_benchmark')]
            samples.append(float(np.concatenate(values).mean()))
        report['pair_bootstrap_interval'] = {'lower': float(np.quantile(samples, .025)),
                                           'upper': float(np.quantile(samples, .975)),
                                           'interpretation': 'Stratified pair bootstrap, seeds averaged within pairs; not an interval for unseen-domain transfer. SWE-Rebench has only one pair.'}
    write_json(root/'decision_summary.json', report)
    print(json.dumps(report, indent=2))
    if decisions:
        print(pd.DataFrame(decisions).to_string(index=False))


if __name__ == '__main__':
    main()
