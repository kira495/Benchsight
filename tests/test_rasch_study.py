from dataclasses import replace
import importlib.util
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from benchsight.baselines import ConstantBaseline
from benchsight.data import CanonicalDataset
from benchsight.features import FeatureConfig
from benchsight.rasch_study import Candidate, RaschStudy, StudyConfig, choose
from benchsight.semantic import SemanticBlock, SemanticConfig, window_starts
from benchsight.simulator import evaluate_baseline
from test_feature_rasch import synthetic_dataset, SMALL_FEATURES


def dataset():
    base = synthetic_dataset(8)
    inputs, responses, benchmarks = [], [], []
    for name in ('a', 'b', 'c', 'd', 'aux'):
        i = base.inputs[base.inputs.benchmark_id.eq('train-a')].copy()
        r = base.responses[base.responses.benchmark_id.eq('train-a')].copy()
        for frame in (i, r):
            frame['benchmark_id'] = name
            for column in ('input_id', 'item_id', 'response_id'):
                if column in frame:
                    frame[column] = name+'-'+frame[column]
        if name != 'aux':
            y = ((np.arange(len(i))+ord(name)) % 3 != 0).astype(float)
            i['response_mean'], r['response'] = y, y
        i['response_variance'] = 0.
        inputs.append(i); responses.append(r)
        benchmarks.append({'benchmark_id': name, 'categorical': name != 'aux'})
    return CanonicalDataset(pd.concat(inputs, ignore_index=True), pd.concat(responses, ignore_index=True), pd.DataFrame(benchmarks))


CONFIG = StudyConfig(seeds=(0,), min_items=2, l2_values=(.01,), multipliers=(1.,), priors=(1.,), features=SMALL_FEATURES)


def test_aggregate_evaluator_exact_and_resume(tmp_path):
    study = RaschStudy(dataset(), tmp_path, CONFIG)
    result = study.evaluate(('a', 'b', 'c', 'aux'), Candidate(), 'd', control=ConstantBaseline(), export='constant', predictions=True)
    protocols = [p['protocol'] for p in study.protocols('d')]
    b, p = evaluate_baseline(ConstantBaseline(), protocols, fold_benchmark='d')
    assert result['alc'] == pytest.approx(p.brier_alc.mean(), abs=1e-14)
    actual = pd.read_parquet(tmp_path/'evaluations/constant/d/budgets.parquet')
    assert actual.brier.to_numpy() == pytest.approx(b.brier.to_numpy(), abs=1e-14)
    predictions = pd.read_parquet(tmp_path/'evaluations/constant/d/predictions.parquet')
    assert 'item_content' not in predictions
    RaschStudy(dataset(), tmp_path, CONFIG, resume=True)
    with pytest.raises(ValueError, match='Incompatible'):
        RaschStudy(dataset(), tmp_path, replace(CONFIG, seeds=(1,)), resume=True)


def test_nested_selection_isolated_from_outer_labels_and_calibration_crossfit(tmp_path):
    data = dataset()
    train = ('a', 'b', 'c', 'aux')
    study = RaschStudy(data, tmp_path/'original', CONFIG, progress=lambda _: None)
    selected = study.select(train, stage='tune')
    changed_inputs, changed_responses = data.inputs.copy(), data.responses.copy()
    mask = changed_inputs.benchmark_id.eq('d')
    changed_inputs.loc[mask, 'response_mean'] = 1-changed_inputs.loc[mask, 'response_mean']
    mask = changed_responses.benchmark_id.eq('d')
    changed_responses.loc[mask, 'response'] = 1-changed_responses.loc[mask, 'response']
    changed = CanonicalDataset(changed_inputs, changed_responses, data.benchmarks)
    other = RaschStudy(changed, tmp_path/'changed', CONFIG, progress=lambda _: None)
    assert other.select(train, stage='tune') == selected
    first = sorted((tmp_path/'original/cache/models').glob('*.json'))
    second = sorted((tmp_path/'changed/cache/models').glob('*.json'))
    assert [p.name for p in first] == [p.name for p in second]
    for path in (tmp_path/'original/cache/calibration').glob('*.json'):
        obj = json.loads(path.read_text())
        assert 'd' not in obj['training_data']
        for fold in obj['crossfits']:
            assert fold['heldout'] not in fold['training_ids']
            assert 'd' not in fold['training_ids']
            assert set(fold['training_ids']) <= set(obj['training_data'])
    # Stronger check: change an INNER validation fold; its training calibrator
    # (including all upstream model fits) must remain identical.
    candidate = Candidate(calibration='affine', l2=.01)
    cal = study.calibration(('a', 'b', 'aux'), candidate)
    i, r = data.inputs.copy(), data.responses.copy()
    i.loc[i.benchmark_id.eq('c'), 'response_mean'] = .123
    r.loc[r.benchmark_id.eq('c'), 'response'] = .123
    inner_changed = RaschStudy(CanonicalDataset(i, r, data.benchmarks), tmp_path/'inner_changed', CONFIG, progress=lambda _: None)
    assert inner_changed.calibration(('a', 'b', 'aux'), candidate) == cal


def test_semantic_chunking_cache_and_serialization(tmp_path, monkeypatch):
    config = SemanticConfig('unused', 'a'*40, str(tmp_path))
    block = SemanticBlock(config)
    calls = []
    def embed(content):
        calls.append(content)
        return np.ones(1152, dtype=np.float32)/np.sqrt(1152)
    monkeypatch.setattr(block, '_embed', embed)
    content = 'x'*155658
    first = block.encode([{'item_content': content}, {'item_content': content}])
    second = block.encode([{'item_content': content}])
    assert len(calls) == 1
    assert first.row_indices.tolist() == [0, 0]
    assert first.matrix.toarray() == pytest.approx(second.matrix.toarray())
    starts = window_starts(100000, 480, 8)
    assert len(starts) == 8 and starts[0] == 0 and starts[-1] == 100000-480
    assert block.cache_key(content) != SemanticBlock(replace(config, revision='b'*40)).cache_key(content)
    joblib.dump(block, tmp_path/'block.joblib')
    restored = joblib.load(tmp_path/'block.joblib')
    assert restored._model is None
    assert restored.encode([{'item_content': content}]).matrix.toarray() == pytest.approx(second.matrix.toarray())


def test_ties_and_categorical_scope(tmp_path):
    study = RaschStudy(dataset(), tmp_path, CONFIG)
    assert study.training_ids(study.all_ids, Candidate(scope='categorical')) == ('a', 'b', 'c', 'd')
    from dataclasses import asdict
    simple = {'valid': True, 'alc': .2, 'candidate': asdict(Candidate(l2=.1))}
    complex_ = {'valid': True, 'alc': .19995, 'candidate': asdict(Candidate(calibration='affine', adaptation='posterior'))}
    assert choose([complex_, simple]) == simple


def test_failed_candidate_is_recorded_cached_and_excluded(tmp_path, monkeypatch):
    study = RaschStudy(dataset(), tmp_path, CONFIG, progress=lambda _: None)
    def failed_evaluation(*args, **kwargs):
        raise RuntimeError('Calibration failed: ABNORMAL')
    monkeypatch.setattr(study, 'evaluate', failed_evaluation)
    candidate = Candidate(calibration='affine')
    failed = study.score(('a', 'b', 'c', 'aux'), candidate)
    assert not failed['valid']
    assert failed['failure'] == 'RuntimeError: Calibration failed: ABNORMAL'
    assert 'alc' not in failed
    monkeypatch.setattr(study, 'evaluate', lambda *a, **kw: pytest.fail('Failed candidate should resume from its recorded result'))
    # JSON checkpoints normalize the removed-group tuple to an array.
    assert study.score(('a', 'b', 'c', 'aux'), candidate) == json.loads(json.dumps(failed))
    from dataclasses import asdict
    valid = {'valid': True, 'alc': .2, 'candidate': asdict(Candidate())}
    assert choose([failed, valid]) == valid


def test_all_stages_end_to_end_with_frozen_stub_encoder(tmp_path, monkeypatch):
    def embed(self, content):
        rng = np.random.default_rng(int(self.cache_key(content)[:8], 16))
        vector = rng.normal(size=1152).astype(np.float32)
        return vector/np.linalg.norm(vector)
    monkeypatch.setattr(SemanticBlock, '_embed', embed)
    semantic = SemanticConfig(str(tmp_path/'encoder'), 'a'*40, str(tmp_path/'embedding_cache'))
    cfg = replace(CONFIG, features=replace(SMALL_FEATURES, semantic=semantic))
    study = RaschStudy(dataset(), tmp_path/'study', cfg, progress=lambda _: None)
    # Force the weak-item diagnostic branch while preserving all fitted scores.
    evaluate = study.evaluate
    def weak_item_signal(*args, **kwargs):
        result = evaluate(*args, **kwargs)
        result['b31_gain'] = 0.
        return result
    monkeypatch.setattr(study, 'evaluate', weak_item_signal)
    study.fixed(measurements=True)
    study.nested('semantic', predictions=True)
    assert (study.output/'final_model.joblib').exists()
    summary = pd.read_csv(study.output/'aggregate.csv').set_index('model')
    assert summary.loc['selected_semantic', 'folds'] == 4
    assert summary.loc['selected_semantic', 'curves'] == 8
    selections = list((study.output/'selections').glob('*/semantic.json'))
    assert len(selections) == 5  # Four outer procedures plus final all-data selection.
    assert any(json.loads(p.read_text())['gate']['triggered'] for p in selections)
    spec = importlib.util.spec_from_file_location('check_rasch_study', Path(__file__).resolve().parents[1]/'scripts/check_rasch_study.py')
    auditor = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(auditor)
    audited = auditor.check_group_ablations(study.output, study.manifest)
    expected_count = sum(len(Candidate.from_dict(json.loads(p.read_text())['candidate']).groups())
                         for p in (study.output/'evaluations/selected_semantic').glob('*/configuration.json'))
    assert len(audited) == expected_count
    # Missing ablations must fail completion even when selected-model scores exist.
    first = audited[0]
    missing = study.output/'evaluations'/f"selected_without_{first['removed_group']}"/first['benchmark']/'configuration.json'
    saved = missing.read_text()
    missing.unlink()
    with pytest.raises(AssertionError, match='Missing grouped removal'):
        auditor.check_group_ablations(study.output, study.manifest)
    missing.write_text(saved)
    model = joblib.load(study.output/'final_model.joblib')
    assert 0 <= model.predict(dataset().inputs.iloc[0].to_dict()) <= 1
    # Resume performs no model fitting for an existing nested selection.
    resumed = RaschStudy(dataset(), study.output, cfg, resume=True, progress=lambda _: None)
    monkeypatch.setattr(resumed, 'score', lambda *args: pytest.fail('Cached selection recomputed'))
    resumed.select(('a', 'b', 'c', 'aux'), stage='semantic')


def test_encoder_can_be_added_after_gate_without_invalidating_lexical_cache(tmp_path):
    study = RaschStudy(dataset(), tmp_path, CONFIG)
    key = study.key(('a', 'b'), Candidate(), 'model')
    cfg = replace(CONFIG, features=replace(SMALL_FEATURES, semantic=SemanticConfig('local', 'a'*40, str(tmp_path/'cache'))))
    resumed = RaschStudy(dataset(), tmp_path, cfg, resume=True)
    assert resumed.key(('a', 'b'), Candidate(), 'model') == key
    assert (tmp_path/'manifest.before_encoder.json').exists()
