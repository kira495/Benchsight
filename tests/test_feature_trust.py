from dataclasses import asdict, replace
import json

import joblib
import numpy as np
import pandas as pd
import pytest

from benchsight.baselines import AcquiredLabel
from benchsight.data import CanonicalDataset, ITEM_FIELDS, SUBJECT_FIELDS
from benchsight.feature_trust import (
    FeatureTrustStudy, TrustCandidate, choose_trust, scaled_model,
)
from benchsight.rasch import training_targets
from benchsight.semantic import SemanticBlock, SemanticConfig
from test_rasch_study import CONFIG, dataset


@pytest.fixture
def trust_config(tmp_path, monkeypatch):
    def embed(self, content):
        rng = np.random.default_rng(int(self.cache_key(content)[:8], 16))
        vector = rng.normal(size=1152).astype(np.float32)
        return vector/np.linalg.norm(vector)
    monkeypatch.setattr(SemanticBlock, "_embed", embed)
    semantic = SemanticConfig(str(tmp_path/"encoder"), "a"*40, str(tmp_path/"embedding-cache"))
    return replace(CONFIG, features=replace(CONFIG.features, semantic=semantic))


def test_candidate_groups_and_ties():
    assert not any(g.startswith("subject_") for g in TrustCandidate(subject_mode="none").groups())
    assert "subject_identity" not in TrustCandidate(subject_mode="config_time").groups()
    assert "subject_config" in TrustCandidate(subject_mode="config_time").groups()
    assert len(TrustCandidate().groups()) == 5
    scores = [
        {"valid": True, "alc": .2, "candidate": asdict(TrustCandidate(subject_mode=s, item_scale=k))}
        for s, k in (("full", 1), ("none", 0), ("config_time", .5))
    ]
    assert choose_trust(scores) == scores[1]
    with pytest.raises(ValueError):
        TrustCandidate(item_scale=float("nan"))
    with pytest.raises(ValueError):
        TrustCandidate(subject_mode="unknown")


def test_centered_scaling_training_reference_and_runtime(tmp_path, trust_config):
    study = FeatureTrustStudy(dataset(), tmp_path/"study", trust_config, progress=lambda _: None)
    ids = ("a", "b", "c")
    candidate = TrustCandidate()
    full = study.model(ids, candidate)
    half = study.model(ids, replace(candidate, item_scale=.5))
    zero = study.model(ids, replace(candidate, item_scale=0))
    records = study.subset(ids).inputs.to_dict("records")
    z1, zh, z0 = (m.base_logits(records) for m in (full, half, zero))
    _, weights = training_targets(study.subset(ids))
    assert weights @ z0 == pytest.approx(weights @ z1, abs=1e-12)
    assert zh == pytest.approx((z1+z0)/2, abs=1e-12)
    assert full.trust_["training_mean_difficulty"] == half.trust_["training_mean_difficulty"]
    # Three scales reuse a single unscaled fit.
    assert len(list((study.output/"cache/models").glob("*.joblib"))) == 1
    # No item effect after scaling, including newly represented items.
    same_subject = [dict(records[0], item_content=text) for text in ("new easy", "new hard")]
    assert zero.base_logits(same_subject)[0] == pytest.approx(zero.base_logits(same_subject)[1])
    # Model API / encoded evaluator / serialized adapter must agree after adaptation.
    targets = study.subset(("d",)).inputs.to_dict("records")
    assert study.logits(ids, replace(candidate, item_scale=.5), "d") == pytest.approx(half.base_logits(targets))
    def pair(row):
        return [{f: row.get(f, "") for f in SUBJECT_FIELDS},
                {f: row.get(f, "") for f in ITEM_FIELDS}]
    # Use exactly the public adapter's allowlisted subject/item fields.
    flattened = [{**pair(row)[0], **pair(row)[1]} for row in targets]
    expected = half.predict_many(flattened, [
        AcquiredLabel(flattened[0], .73), AcquiredLabel(flattened[1], 0.),
    ])
    joblib.dump(half, tmp_path/"half.joblib")
    restored = joblib.load(tmp_path/"half.joblib")
    actual = [restored.predict_input(pair(row), [[pair(targets[0]), .73], [pair(targets[1]), 0.]]) for row in targets]
    assert actual == pytest.approx(expected, abs=1e-12)
    no_subject = study.model(ids, TrustCandidate(subject_mode="none", item_scale=0))
    assert not any(g.startswith("subject_") for g in no_subject.coef_)
    assert np.ptp(no_subject.base_logits(targets)) == 0


def test_kappa_one_exact_and_no_mutation(tmp_path, trust_config):
    study = FeatureTrustStudy(dataset(), tmp_path/"study", trust_config, progress=lambda _: None)
    model = study.model(("a", "b"), TrustCandidate())
    target = dataset().inputs.iloc[0].to_dict()
    before = model.base_logits([target]).copy()
    scaled = scaled_model(model, 1, 100)
    assert scaled.base_logits([target]) == pytest.approx(before, abs=0)
    scaled_model(model, 0, 100)
    assert model.base_logits([target]) == pytest.approx(before, abs=0)


def test_selection_isolated_and_resume(tmp_path, trust_config):
    data = dataset()
    first = FeatureTrustStudy(data, tmp_path/"original", trust_config, progress=lambda _: None)
    selected = first.select_trust(("a", "b", "c"))
    i, r = data.inputs.copy(), data.responses.copy()
    i.loc[i.benchmark_id.eq("d"), "response_mean"] = .123
    r.loc[r.benchmark_id.eq("d"), "response"] = .123
    changed = FeatureTrustStudy(CanonicalDataset(i, r, data.benchmarks), tmp_path/"changed",
                                trust_config, progress=lambda _: None)
    assert changed.select_trust(("a", "b", "c")) == selected
    assert len(selected["candidates"]) == 15
    assert selected["selected_subject"]["candidate"]["item_scale"] == 1
    assert (selected["selected_subject"]["candidate"]["subject_mode"] ==
            selected["selected_trust"]["candidate"]["subject_mode"])
    for path in (first.output/"cache/models").glob("*.json"):
        assert "d" not in json.loads(path.read_text())["training_ids"]
    resumed = FeatureTrustStudy(data, first.output, trust_config, resume=True, progress=lambda _: None)
    assert resumed.select_trust(("a", "b", "c")) == json.loads(json.dumps(selected))


def test_controlled_end_to_end_exports(tmp_path, trust_config):
    study = FeatureTrustStudy(dataset(), tmp_path/"study", trust_config, progress=lambda _: None)
    study.run_controlled()
    assert len(list((study.output/"selections").glob("*/trust.json"))) == 5
    summary = pd.read_csv(study.output/"aggregate.csv").set_index("model")
    assert len(summary) == 18  # Fifteen fixed arms, two selectors, Beta.
    assert summary.folds.eq(4).all()
    model = joblib.load(study.output/"stage_a_model.joblib")
    manifest = json.loads((study.output/"stage_a_model_manifest.json").read_text())
    assert model.trust_["item_scale"] == manifest["selection"]["candidate"]["item_scale"]
    assert model.groups == TrustCandidate.from_dict(manifest["selection"]["candidate"]).groups()
    assert 0 <= model.predict(dataset().inputs.iloc[0].to_dict()) <= 1
    from test_feature_trust_reports import module
    audit = module("check_feature_trust")
    assert len(audit.check_selections(study.output, study.categorical, trust_config.tie_tolerance)) == 10
    assert audit.check_metrics(study.output, study.categorical) < 1e-12
    assert audit.check_runtime(study)["comparisons"] > 0
    # Verify that completion checks reject a missing selection rather than
    # interpreting absent evidence as success.
    checkpoint = next((study.output/"selections").glob("*/trust.json"))
    saved = checkpoint.read_text()
    checkpoint.unlink()
    with pytest.raises(AssertionError, match="Missing or extra"):
        audit.check_selections(study.output, study.categorical, trust_config.tie_tolerance)
    checkpoint.write_text(saved)
