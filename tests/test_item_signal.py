from dataclasses import replace
import importlib.util
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from benchsight.data import CanonicalDataset, ITEM_FIELDS, SUBJECT_FIELDS
from benchsight.item_signal import (
    GROUPS, ItemSignalStudy, SignalConfig, arm_name, choose_penalty,
    item_groups, penalty_config, static_metrics, subset,
)
from benchsight.rasch import FeatureRaschModel, RaschConfig, training_targets
from benchsight.semantic import SemanticBlock, SemanticConfig
from test_rasch_study import CONFIG, dataset


def signal_data():
    data = dataset()
    inputs = data.inputs.copy()
    # Keep subjects on the same task together, but domains have distinct tasks.
    inputs.item_content = inputs.benchmark_id + " " + inputs.item_content
    inputs["response_min"] = inputs.response_mean
    inputs["response_max"] = inputs.response_mean
    return CanonicalDataset(inputs, data.responses, data.benchmarks)


@pytest.fixture
def signal_features(tmp_path, monkeypatch):
    def embed(self, content):
        rng = np.random.default_rng(int(self.cache_key(content)[:8], 16))
        value = rng.normal(size=1152).astype(np.float32)
        return value / np.linalg.norm(value)
    monkeypatch.setattr(SemanticBlock, "_embed", embed)
    semantic = SemanticConfig(str(tmp_path / "encoder"), "a"*40, str(tmp_path / "cache"))
    return replace(CONFIG.features, semantic=semantic)


SMALL = SignalConfig(item_penalties=(.001, .1), folds=2, acquisition_seeds=(0,), min_items=2)


def test_groups_union_duplicates_variants_and_outcome_independence():
    data = signal_data().inputs.iloc[:5].copy()
    data["item_id"] = ["a", "b", "c", "c", "d"]
    data["item_content"] = ["same", "same", "same", "changed", ""]
    first = item_groups(data)
    assert len(set(first[:4])) == 1
    assert first[4] != first[0]
    data["response_mean"], data["subject_id"], data["interactors"] = .73, "new", "new"
    assert np.array_equal(item_groups(data), first)
    shuffled = data.sample(frac=1, random_state=3)
    mapping = dict(zip(shuffled.index, item_groups(shuffled)))
    assert [mapping[i] for i in data.index] == list(first)


def test_penalties_and_anchor_equivalence(tmp_path, signal_features):
    cfg = penalty_config(.001)
    assert cfg.l2 == .1
    assert dict(cfg.group_penalties) == {"subject_identity": 10., "item_structure": .01, "item_semantic": .01}
    study = ItemSignalStudy(signal_data(), tmp_path / "study", signal_features, SMALL)
    train, test = study.domain_split(("d",), "d")
    model, _ = study.fit(train, .1)
    data = subset(study.data, train)
    old = FeatureRaschModel(groups=GROUPS, feature_config=signal_features,
                            config=RaschConfig(l2=.1, group_penalties=(("subject_identity", 10.),))).fit(data)
    rows = study.data.inputs.iloc[test].to_dict("records")
    assert model.base_logits(rows) == pytest.approx(old.base_logits(rows), abs=1e-12)
    _, w = training_targets(data)
    z = model.base_logits(data.inputs.to_dict("records"))
    flat = np.full(len(data.inputs), model.intercept_-model.signal_mean_difficulty_)
    encoded = model.features.transform(data.inputs.to_dict("records"))
    for group in GROUPS:
        if group.startswith("subject_"):
            block = encoded[group]
            flat += np.asarray(block.matrix @ model.coef_[group]).ravel()[block.row_indices]
    assert w @ flat == pytest.approx(w @ z, abs=1e-12)


def test_split_purging_and_training_isolation(tmp_path, signal_features):
    data = signal_data()
    data.inputs.loc[data.inputs.benchmark_id.eq("d"), "item_content"] = "duplicate"
    first_a = data.inputs.index[data.inputs.benchmark_id.eq("a")][0]
    data.inputs.loc[first_a, "item_content"] = "duplicate"
    original = ItemSignalStudy(data, tmp_path / "one", signal_features, SMALL)
    train, test = original.domain_split(("d",), "d")
    original.check_split(train, test)
    assert data.inputs.loc[first_a, "input_id"] not in set(original.data.inputs.iloc[train].input_id)
    with pytest.raises(ValueError, match="leakage"):
        original.check_split(test, test)
    a, _ = original.fit(train, .001)
    changed = CanonicalDataset(data.inputs.copy(), data.responses.copy(), data.benchmarks)
    changed.inputs.loc[changed.inputs.benchmark_id.eq("d"), "response_mean"] = .73
    changed.responses.loc[changed.responses.benchmark_id.eq("d"), "response"] = .73
    other = ItemSignalStudy(changed, tmp_path / "two", signal_features, SMALL)
    b, _ = other.fit(train, .001)
    assert np.array_equal(original.fold, other.fold)
    for group in a.groups:
        assert np.array_equal(a.coef_[group], b.coef_[group])
    assert a.intercept_ == b.intercept_


def test_native_fractional_repeats_exact_brier_and_auc():
    frame = pd.DataFrame({"benchmark_id": ["b", "b"], "subject_id": ["s", "s"], "item_id": ["1", "2"],
                          "response_mean": [.5, .73], "response_count": [2, 1], "response_variance": [.25, 0],
                          "response_min": [0., .73], "response_max": [1., .73]})
    p = np.array([.2, .8])
    result = static_metrics(frame, np.log(p/(1-p))).iloc[0]
    assert result.brier == pytest.approx(np.mean((np.array([0, 1, .73])-np.array([.2, .2, .8]))**2))
    assert not result.auc_defined
    assert result.repeat_variance == pytest.approx(1/6)
    assert result.brier == pytest.approx(result.decomposition_brier)


def test_selection_tie_rule():
    scores = [{"item_penalty": .001, "alc": .2}, {"item_penalty": .1, "alc": .20005},
              {"item_penalty": 1., "alc": .21}]
    assert choose_penalty(scores, .0001)["item_penalty"] == .1
    with pytest.raises(ValueError):
        choose_penalty([], .0001)
    with pytest.raises(ValueError):
        SignalConfig(item_penalties=(0.,))


def test_diagnostic_recovers_known_transferable_difficulty(tmp_path, signal_features, monkeypatch):
    def informative_embedding(self, content):
        vector = np.zeros(1152, dtype=np.float32)
        vector[0] = 1 if "difficult" in content else -1
        return vector
    monkeypatch.setattr(SemanticBlock, "_embed", informative_embedding)
    data = signal_data()
    data.inputs["response_mean"] = np.where(data.inputs.item_content.str.contains("difficult"), .1, .9)
    data.inputs["response_min"] = data.inputs.response_mean
    data.inputs["response_max"] = data.inputs.response_mean
    values = data.inputs.set_index("input_id").response_mean
    data.responses["response"] = data.responses.input_id.map(values)
    study = ItemSignalStudy(data, tmp_path / "positive_control", signal_features, SMALL, progress=lambda _: None)
    train, test = study.domain_split(("d",), "d")
    weak, _ = study.fit(train, .0001)
    strong, _ = study.fit(train, 1.)
    frame = study.data.inputs.iloc[test]
    low = static_metrics(frame, weak.base_logits(frame.to_dict("records")))
    high = static_metrics(frame, strong.base_logits(frame.to_dict("records")))
    assert low.item_gain.mean() > .1
    assert low.brier.mean() < .01
    assert low.brier.mean() < high.brier.mean()
    assert not low.auc_defined.any()  # The synthetic graded targets remain graded.


def test_full_study_resume_selection_isolation_and_runtime(tmp_path, signal_features):
    data = signal_data()
    study = ItemSignalStudy(data, tmp_path / "study", signal_features, SMALL, progress=lambda _: None)
    study.run()
    assert len(list((study.output / "selections").glob("*.json"))) == 4
    curves = pd.read_parquet(study.output / "outer_pairs.parquet")
    assert set(curves.arm) == {"item_l2_0.001", "item_l2_0.1", "subject_only", "nested_selected"}
    matched = pd.read_parquet(study.output / "matched_items.parquet")
    assert set(matched.regime) == {"familiar_domain", "unseen_domain"}
    for fold in range(SMALL.folds):
        study.check_split(*study.within_split(fold))
    changed = CanonicalDataset(data.inputs.copy(), data.responses.copy(), data.benchmarks)
    changed.inputs.loc[changed.inputs.benchmark_id.eq("d"), "response_mean"] = .73
    changed.responses.loc[changed.responses.benchmark_id.eq("d"), "response"] = .73
    other = ItemSignalStudy(changed, tmp_path / "changed", signal_features, SMALL, progress=lambda _: None)
    assert other.select("d") == json.loads((study.output / "selections/d.json").read_text())
    resumed = ItemSignalStudy(data, study.output, signal_features, SMALL, resume=True, progress=lambda _: None)
    resumed.run()
    with pytest.raises(ValueError, match="identical provenance"):
        ItemSignalStudy(data, study.output, signal_features, replace(SMALL, split_seed=4), resume=True)
    train, test = study.domain_split(("d",), "d")
    model, key = study.fit(train, .001)
    restored = joblib.load(study.output / "fits" / key / "item_l2_0.001.joblib")
    rows = study.data.inputs.iloc[test].to_dict("records")
    def public(row):
        return [{f: row.get(f, "") for f in SUBJECT_FIELDS}, {f: row.get(f, "") for f in ITEM_FIELDS}]
    assert restored.predict_input(public(rows[0]), [[public(rows[1]), .73]]) == pytest.approx(
        model.predict_input(public(rows[0]), [[public(rows[1]), .73]]), abs=1e-12)
    spec = importlib.util.spec_from_file_location("check_item_signal", Path(__file__).parents[1] / "scripts/check_item_signal.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    result = module.audit(study)
    assert result["complete"] and result["public_api_comparisons"] > 0
    spec = importlib.util.spec_from_file_location("report_item_signal", Path(__file__).parents[1] / "scripts/report_item_signal.py")
    reporter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reporter)
    reporter.report(study.output)
    assert (study.output / "evidence_summary.md").is_file()
    assert len(pd.read_csv(study.output / "outer_summary.csv")) == 7
    marker = next((study.output / "evaluations/outer").glob("*/*/complete.json"))
    marker.unlink()
    with pytest.raises(AssertionError, match="Missing evaluation"):
        module.audit(study)
