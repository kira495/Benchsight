import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def module(name):
    path = Path(__file__).resolve().parents[1]/"scripts"/f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def test_residual_contrast_cancels_pair_bias_and_does_not_count_seeds_as_subjects():
    report = module("report_feature_trust")
    info, predictions = [], []
    for s in range(3):
        for item in range(40):
            tag = int(item < 20)
            identifier = f"{s}-{item}"
            info.append({"input_id": identifier, "item_id": str(item),
                         "hint_code": tag, "long_text": 0, "short_text": 1, "code_fence": 0})
            for seed in range(3):
                # Vary overall subject bias but hold tag contrast at 0.2.
                residual = .05*s + .2*tag
                predictions.append({
                    "input_id": identifier, "benchmark_id": "a", "subject_id": str(s),
                    "seed": seed, "budget": 31, "response_count": 1,
                    "response_mean": .5+residual, "probability": .5,
                })
    cells, subjects, summary, items = report.residual_tables(pd.DataFrame(predictions), pd.DataFrame(info))
    assert len(subjects) == 3
    assert subjects.contrast.to_numpy() == pytest.approx(np.full(3, .2))
    assert summary.iloc[0].subjects == 3  # Not nine subject-seed replicates.
    assert summary.iloc[0].between_subject_sd < 1e-12
    assert summary.iloc[0].descriptive_support
    assert items.subjects.eq(3).all()


def test_descriptors_ignore_outcomes_and_unapproved_metadata():
    report = module("report_feature_trust")
    base = pd.DataFrame([{
        "input_id": "x", "item_id": "i", "item_content": "Implement the function",
        "item_features": '{"language":"python","answer":0,"score":0}',
        "response_mean": 0.,
    }])
    changed = base.copy()
    changed["response_mean"] = 1
    changed["item_features"] = '{"language":"python","answer":1,"score":1}'
    assert report.descriptors(base).equals(report.descriptors(changed))


def test_historical_restore_preserves_provenance_and_rejects_changed_hash(tmp_path):
    import json
    from benchsight.feature_trust import FeatureTrustStudy
    from test_rasch_study import CONFIG, dataset
    original = FeatureTrustStudy(dataset(), tmp_path/"study", CONFIG, progress=lambda _: None)
    path = original.output/"manifest.json"
    manifest = json.loads(path.read_text())
    # Simulate the historical manifest predating independent later modules.
    manifest["source"].pop("feature_refinement.py")
    path.write_text(json.dumps(manifest))
    restore = module("historical_study").restore_historical_study
    before = path.read_bytes()
    restored = restore(FeatureTrustStudy, dataset(), original.output, CONFIG)
    assert restored.manifest == manifest
    assert path.read_bytes() == before
    assert restored.fingerprints == original.fingerprints
    manifest["source"]["features.py"] = "0"*64
    path.write_text(json.dumps(manifest))
    with pytest.raises(AssertionError, match="features.py"):
        restore(FeatureTrustStudy, dataset(), original.output, CONFIG)
