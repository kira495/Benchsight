from dataclasses import replace
import json

import joblib
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from benchsight.data import CanonicalDataset, ITEM_FIELDS, SUBJECT_FIELDS
from benchsight.feature_refinement import (
    FeatureRefinementStudy, RefinedCandidate, backbones, choose_refined,
)
from benchsight.feature_trust import scaled_model
from benchsight.rasch import FeatureRaschModel, RaschConfig, training_targets
from benchsight.refined_features import (
    FINE_GROUPS, INTERACTION, PARENTS, RefinedFeatures,
    RefinedRaschModel, requirement_features,
)
from benchsight.residual_gate import matched_residual_contrasts, summarize_gate
from test_feature_trust import trust_config
from test_rasch_study import dataset


def test_fine_partition_exact_and_fit_equivalent(trust_config):
    data = dataset()
    records = data.inputs.to_dict("records")
    _, weights = training_targets(data)
    features = RefinedFeatures(trust_config.features)
    encoded = features.fit_transform(records, weights)
    parent = features.parent.transform(records)
    for group, children in PARENTS.items():
        restored = sparse.lil_matrix(parent[group].matrix.shape)
        for child in children:
            restored[:, features.columns[child]] = encoded[child].matrix
        assert (restored.tocsr()-parent[group].matrix).nnz == 0
    original = FeatureRaschModel(
        groups=tuple(PARENTS), feature_config=trust_config.features,
        config=RaschConfig(l2=.1, group_penalties=(("subject_identity", 10.),)),
    ).fit_encoded(data, features.parent, parent)
    refined = RefinedRaschModel(
        feature_config=trust_config.features,
        config=RaschConfig(l2=.1, group_penalties=tuple((g, 10.) for g in PARENTS["subject_identity"])),
    ).fit_encoded(data, features, encoded)
    assert refined.base_logits(records) == pytest.approx(original.base_logits(records), abs=1e-7)
    assert refined.fit_diagnostics_["objective"] == pytest.approx(original.fit_diagnostics_["objective"], abs=1e-12)


def test_additions_and_interactions_are_outcome_blind(trust_config):
    records = dataset().inputs.to_dict("records")
    changed = [dict(r, subject_id="unknown", item_id="other", benchmark_id="never",
                    response_mean=.123, response_count=999, response_variance=.7) for r in records]
    features = RefinedFeatures(trust_config.features)
    first = features.fit_transform(records)
    second = features.transform(changed)
    for group in features.groups:
        a, b = first[group], second[group]
        assert (a.matrix[a.row_indices]-b.matrix[b.row_indices]).nnz == 0
    assert requirement_features("Figure 2 shows a chart. Read the image below.", "item_visual")["visual_reference"] > 0
    assert requirement_features("You must click then select exactly one option.", "item_actions")["constraints"] > 0
    assert len(FINE_GROUPS) == 15 and len(backbones()) == 22
    with pytest.raises(ValueError):
        RefinedCandidate(added=("answer",))


def test_small_interaction_changes_ranking_and_survives_item_shrinkage(tmp_path, trust_config):
    model = RefinedRaschModel(groups=(INTERACTION,), feature_config=trust_config.features).fit(dataset())
    model.intercept_ = 0.
    model.coef_[INTERACTION][:] = 0.
    model.coef_[INTERACTION][6] = 2.
    block = model.features.interaction
    block.subject_mean[0], block.subject_sd[0] = .5, .2
    block.task_mean[6], block.task_sd[6] = .5, .5
    records = [
        {"normalized_name": name, "item_content": text}
        for name in ("Custom 10B", "Custom 100B")
        for text in ("ordinary question", "```python\npass\n```")
    ]
    p = model.predict_many(records)
    assert p[0] > p[1] and p[2] < p[3]
    shrunk = scaled_model(model, 0., 0.)
    assert shrunk.predict_many(records) == pytest.approx(p)
    joblib.dump(shrunk, tmp_path/"model.joblib")
    restored = joblib.load(tmp_path/"model.joblib")
    for row, expected in zip(records, p):
        pair = [{f: row.get(f, "") for f in SUBJECT_FIELDS},
                {f: row.get(f, "") for f in ITEM_FIELDS}]
        assert restored.predict_input(pair) == pytest.approx(expected)


def test_shared_item_gate_detects_replicated_interaction_not_constant_bias():
    rows = []
    for subject in range(10):
        for item in range(120):
            tagged = item < 60
            y = .5 + (.35 if subject >= 5 else -.35)*(1 if tagged else -1)
            rows.append({
                "subject_id": f"s{subject}", "item_id": f"arbitrary-{subject}-{item}",
                "item_content": f"Example {item} " + ("```code```" if tagged else "plain prose"),
                "item_features": "", "interactors": "", "response_mean": y, "response_count": 1,
            })
    frame = pd.DataFrame(rows)
    contrasts = matched_residual_contrasts(frame, np.zeros(len(frame)))
    code = contrasts[contrasts.descriptor.eq("code_fence")]
    assert code.replicated.any() and not code.replicated.all()
    assert not any(r["opens_gate"] for r in summarize_gate(contrasts))
    frame["response_mean"] = [
        .5 + (.09*int(r["subject_id"][1:])-.405)*(1 if "```" in r["item_content"] else -1)
        for r in rows
    ]
    contrasts = matched_residual_contrasts(frame, np.zeros(len(frame)))
    assert any(r["opens_gate"] for r in summarize_gate(contrasts))
    frame["response_mean"] = [int(r["subject_id"][1:])*.08 for r in rows]
    bias = matched_residual_contrasts(frame, np.zeros(len(frame)))
    assert np.max(abs(bias.half0_contrast)) < 1e-12
    assert not any(r["opens_gate"] for r in summarize_gate(bias))
    frame["item_content"] += frame.subject_id
    assert matched_residual_contrasts(frame, np.zeros(len(frame))).empty


def test_outer_label_isolation_and_resume(tmp_path, trust_config):
    data = dataset()
    first = FeatureRefinementStudy(data, tmp_path/"first", trust_config, progress=lambda _: None)
    chosen = first.select_refined(("a", "b", "c"))
    i, r = data.inputs.copy(), data.responses.copy()
    i.loc[i.benchmark_id.eq("d"), "response_mean"] = .123
    r.loc[r.benchmark_id.eq("d"), "response"] = .123
    changed = FeatureRefinementStudy(CanonicalDataset(i, r, data.benchmarks), tmp_path/"changed",
                                     trust_config, progress=lambda _: None)
    assert changed.select_refined(("a", "b", "c")) == chosen
    assert len(chosen["additive"]["candidates"]) == 66
    assert not chosen["gate"]["opened"]
    for fold in chosen["gate"]["folds"]:
        assert fold["heldout"] not in fold["training_ids"]
        assert "d" not in fold["training_ids"]
    resumed = FeatureRefinementStudy(data, first.output, trust_config, resume=True, progress=lambda _: None)
    assert resumed.select_refined(("a", "b", "c")) == json.loads(json.dumps(chosen))


def test_gated_end_to_end(tmp_path, trust_config, monkeypatch):
    study = FeatureRefinementStudy(dataset(), tmp_path/"study", trust_config, progress=lambda _: None)
    gate = study.interaction_gate
    def open_gate(ids):
        value = gate(ids)
        return dict(value, opened=True)
    monkeypatch.setattr(study, "interaction_gate", open_gate)
    study.run_refinement()
    assert len(list((study.output/"selections").glob("*/refinement.json"))) == 5
    for path in (study.output/"selections").glob("*/refinement.json"):
        selection = json.loads(path.read_text())
        assert len(selection["interaction_candidates"]) == 4
        assert choose_refined(selection["interaction_candidates"]) == selection["selected"]
    summary = pd.read_csv(study.output/"aggregate.csv")
    assert len(summary) == 24 and summary.folds.eq(4).all()
    model = joblib.load(study.output/"final_model.joblib")
    manifest = json.loads((study.output/"final_model_manifest.json").read_text())
    assert model.groups == RefinedCandidate.from_dict(manifest["selection"]["candidate"]).groups()
    assert 0 <= model.predict(dataset().inputs.iloc[0].to_dict()) <= 1


def test_unforced_study_audit_and_report(tmp_path, trust_config):
    from test_feature_trust_reports import module
    study = FeatureRefinementStudy(dataset(), tmp_path/"study", trust_config, progress=lambda _: None)
    study.run_refinement()
    audit = module("check_feature_refinement")
    assert len(audit.check_selections(study)) == 10
    assert len(audit.check_ablation_fits(study)) == 88
    assert audit.check_metrics_and_runtime(study)["runtime_comparisons"] == 96
    report = module("report_feature_refinement")
    assert len(report.report(study.output)) == 24
    checkpoint = next((study.output/"selections").glob("*/refinement.json"))
    saved = checkpoint.read_text()
    value = json.loads(saved)
    value["additive"]["candidates"].pop()
    checkpoint.write_text(json.dumps(value))
    with pytest.raises(AssertionError):
        audit.check_selections(study)
    checkpoint.write_text(saved)


def test_stage_a_encoder_reuse_is_exact(tmp_path, trust_config):
    from benchsight.feature_trust import FeatureTrustStudy, TrustCandidate
    first = FeatureTrustStudy(dataset(), tmp_path/"a", trust_config, progress=lambda _: None)
    first.features(("a", "b"), TrustCandidate())
    second = FeatureRefinementStudy(dataset(), tmp_path/"b", trust_config,
                                     reuse_stage_a=first.output, progress=lambda _: None)
    features, encoded = second.features(("a", "b"))
    provenance = json.loads(next((second.output/"cache/features").glob("*.json")).read_text())
    assert provenance["reused_stage_a"]
    rows = second.subset(("a", "b")).inputs.to_dict("records")
    transformed = features.transform(rows)
    for group in FINE_GROUPS:
        assert (transformed[group].matrix-encoded[group].matrix).nnz == 0
