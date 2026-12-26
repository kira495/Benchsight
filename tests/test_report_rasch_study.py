from dataclasses import asdict
import importlib.util
import json
from pathlib import Path

import pytest

from benchsight.rasch_study import Candidate


SPEC = importlib.util.spec_from_file_location(
    'report_rasch_study', Path(__file__).resolve().parents[1]/'scripts/report_rasch_study.py')
REPORT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(REPORT)


def checkpoint(tmp_path, *, invalid=False, unpaired=False):
    candidates = [
        {'candidate': asdict(Candidate(adaptation='map')), 'valid': True, 'alc': .2},
        {'candidate': asdict(Candidate(adaptation='posterior')), 'valid': True, 'alc': .19},
    ]
    if invalid:
        candidates[1] = {'candidate': candidates[1]['candidate'], 'valid': False, 'failure': 'integration failure'}
    if unpaired:
        candidates.pop()
    path = tmp_path/'selections'/'example'/'adapt.json'
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({'parent_ids': ['a', 'b', 'c'], 'selected': candidates[0], 'candidates': candidates}))


def test_matched_adaptation_holds_every_other_setting_fixed(tmp_path):
    checkpoint(tmp_path)
    rows = REPORT.matched_adaptation_rows(tmp_path, {'a', 'b', 'c', 'd'})
    assert len(rows) == 1
    row = rows[0]
    assert row['heldout'] == 'd'
    assert row['scope_of_scores'] == 'inner validation only'
    assert row['selected_backbone_calibration_prior']
    assert row['posterior_minus_map_inner_alc'] == pytest.approx(-.01)
    assert row['prior_sd'] == 1.


def test_matched_adaptation_preserves_failed_candidate(tmp_path):
    checkpoint(tmp_path, invalid=True)
    row = REPORT.matched_adaptation_rows(tmp_path, {'a', 'b', 'c'})[0]
    assert row['heldout'] == 'final_public_fit'
    assert not row['posterior_valid']
    assert row['posterior_failure'] == 'integration failure'
    assert row['posterior_minus_map_inner_alc'] is None


def test_matched_adaptation_rejects_missing_counterpart(tmp_path):
    checkpoint(tmp_path, unpaired=True)
    with pytest.raises(AssertionError, match='Unpaired'):
        REPORT.matched_adaptation_rows(tmp_path, {'a', 'b', 'c', 'd'})
