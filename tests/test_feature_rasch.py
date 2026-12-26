import joblib
import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from benchsight.baselines import AcquiredLabel
from benchsight.data import CanonicalDataset, SUBJECT_FIELDS
from benchsight.features import FEATURE_GROUPS, FeatureConfig, RaschFeatures, bounded_text, parse_metadata
from benchsight.rasch import FeatureRaschModel, RaschConfig, pair_offset, training_targets
from benchsight.rasch_experiments import RaschExperimentConfig, ablation_deltas, run_feature_rasch_experiments


def synthetic_dataset(n_items=12):
    inputs, responses = [], []
    for benchmark in ("train-a", "train-b"):
        for name, ability in (("small", -1.0), ("large", 1.0)):
            for item in range(n_items):
                hard = bool(item % 2)
                outcome = float(expit(ability - (1 if hard else -1)))
                key = f"{benchmark}-{name}-{item}"
                record = {field: "" for field in SUBJECT_FIELDS}
                record.update({
                    "input_id": key, "subject_id": name, "benchmark_id": benchmark,
                    "item_id": f"{benchmark}-{item}", "normalized_name": name, "provider": "Example",
                    "item_content": f"{'difficult proof theorem' if hard else 'simple arithmetic addition'} task {item}",
                    "item_features": "lang=python", "interactors": "",
                    "response_mean": outcome, "response_count": 1,
                })
                inputs.append(record)
                responses.append({"input_id": key, "response_id": key, "subject_id": name,
                                  "item_id": record["item_id"], "benchmark_id": benchmark, "response": outcome})
    return CanonicalDataset(pd.DataFrame(inputs), pd.DataFrame(responses),
                            pd.DataFrame([{"benchmark_id": name, "categorical": True} for name in ("train-a", "train-b")]))


SMALL_FEATURES = FeatureConfig(word_features=100, char_features=100, identity_char_features=50)


def test_learns_ability_and_difficulty_and_is_additive():
    dataset = synthetic_dataset()
    model = FeatureRaschModel(groups=("subject_identity", "item_words"),
                              feature_config=SMALL_FEATURES, config=RaschConfig(l2=0.0001)).fit(dataset)
    targets = dataset.inputs.iloc[[0, 1, 12, 13]].to_dict("records")
    logits = model.base_logits(targets)
    assert logits[0] > logits[1]  # Easier item, same subject.
    assert logits[2] > logits[0]  # Stronger subject, same item.
    assert logits[2] - logits[0] == pytest.approx(logits[3] - logits[1])
    assert np.mean((expit(logits) - dataset.inputs.iloc[[0, 1, 12, 13]].response_mean) ** 2) < 0.005
    assert model.fit_diagnostics_["converged"]


def test_pair_equal_weights_preserve_repeats_and_fractional_targets():
    dataset = synthetic_dataset(2)
    frame = dataset.inputs.iloc[:3].copy()
    frame["subject_id"] = ["one", "one", "two"]
    frame["response_count"] = [1, 3, 1000]
    frame["response_mean"] = [0.0, 1.0, 0.2]
    dataset = CanonicalDataset(frame, dataset.responses.iloc[:0], dataset.benchmarks)
    y, weights = training_targets(dataset)
    assert weights == pytest.approx([0.125, 0.375, 0.5])
    model = FeatureRaschModel(groups=()).fit(dataset)
    assert model.predict({}, []) == pytest.approx(0.475, abs=1e-5)
    # Duplicating every trial in one pair must not change its total influence.
    frame.loc[frame.subject_id.eq("one"), "response_count"] *= 10
    assert training_targets(dataset)[1] == pytest.approx(weights)


def test_excludes_labels_ids_and_unrecognized_metadata():
    model = FeatureRaschModel(feature_config=SMALL_FEATURES).fit(synthetic_dataset())
    target = synthetic_dataset().inputs.iloc[0].to_dict()
    contaminated = dict(target, subject_id="hidden", benchmark_id="hidden", item_id="hidden",
                        input_id="hidden", collection="secret", response_mean=0.99, response_count=99999,
                        item_features="lang=python;correct=1;difficulty=0.99;paper=secret;problem_idx=99",
                        subject_features_extra="accuracy=0.99;score=1;response=1")
    assert model.predict(target, []) == pytest.approx(model.predict(contaminated, []))


def test_group_removal_removes_signal_and_heldout_vocabulary():
    dataset = synthetic_dataset()
    features = RaschFeatures(("subject_identity", "item_words"), SMALL_FEATURES)
    encoded = features.fit_transform(dataset.inputs.to_dict("records"))
    assert "unseenmarker" not in features.blocks["item_words"].encoder.vocabulary_
    model = FeatureRaschModel(groups=("item_words",), feature_config=SMALL_FEATURES).fit_encoded(dataset, features, encoded)
    target = dataset.inputs.iloc[0].to_dict()
    assert model.predict(target, []) == pytest.approx(model.predict(dict(target, normalized_name="large", provider="New", subject_features_extra="model_config=anything"), []))
    model.predict(dict(target, item_content="unseenmarker"), [])
    assert "unseenmarker" not in features.blocks["item_words"].encoder.vocabulary_
    assert len(encoded["item_words"].matrix.toarray()) == 12  # Not replicated for 4 subject/pair occurrences.


def test_empty_metadata_long_text_unseen_categories_and_persistence(tmp_path):
    dataset = synthetic_dataset(2)
    for field in (*SUBJECT_FIELDS, "item_content", "item_features", "interactors"):
        dataset.inputs[field] = ""
    model = FeatureRaschModel(feature_config=SMALL_FEATURES).fit(dataset)
    targets = [{}, {"item_content": "x" * 100000 + " end", "normalized_name": "Completely New", "release_date": "bad date", "subject_features_extra": "{malformed"}]
    batch = model.predict_many(targets, None)
    assert np.isfinite(batch).all()
    assert all(0 <= p <= 1 for p in batch)
    assert model.predict_many(reversed(targets), []) == pytest.approx(batch[::-1])
    assert [model.predict(target, []) for target in targets] == pytest.approx(batch)
    joblib.dump(model, tmp_path / "model.joblib")
    loaded = joblib.load(tmp_path / "model.joblib")
    assert not loaded._group_cache
    assert loaded.predict_many(targets, []) == pytest.approx(batch)
    encoded = loaded.features.transform(targets)
    loaded._group_cache.clear()
    loaded.cache_encoded(targets, encoded)
    assert loaded.predict_many(targets, []) == pytest.approx(batch)
    text = bounded_text("HEAD" + "x" * 100000 + "TAIL", 64)
    assert len(text) == 64 and text.startswith("HEAD") and text.endswith("TAIL")
    assert parse_metadata('{"lang":"python","nested":{"score":1}}') == {"lang": "python"}


def test_adaptation_is_pair_scoped_finite_and_batch_equivalent():
    dataset = synthetic_dataset()
    model = FeatureRaschModel(groups=("subject_identity", "item_words"), feature_config=SMALL_FEATURES).fit(dataset)
    targets = dataset.inputs.iloc[:4].to_dict("records")
    base = model.predict_many(targets, [])
    labels = [AcquiredLabel(targets[0], 1.0)] * 31
    adapted = model.predict_many(targets, labels)
    assert np.all(np.asarray(adapted) > base)
    assert adapted == pytest.approx([model.predict(target, labels) for target in targets])
    foreign = [AcquiredLabel(dict(targets[0], benchmark_id="foreign"), 1.0),
               AcquiredLabel(dict(targets[0], harness="different configuration"), 1.0)]
    assert model.predict_many(targets, foreign) == pytest.approx(base)
    assert pair_offset(np.full(31, -100.0), np.ones(31), 1.0) == pytest.approx(31.0)
    assert pair_offset(np.full(31, 100.0), np.zeros(31), 1.0) == pytest.approx(-31.0)
    # Same evidence yields the same predictions after arbitrary other calls.
    model.predict({"item_content": "unrelated"}, [])
    assert model.predict_many(targets, labels) == pytest.approx(adapted)
    def competition_input(record):
        return [{field: record.get(field, "") for field in SUBJECT_FIELDS},
                {field: record.get(field, "") for field in ("benchmark_id", "item_content", "item_features", "interactors")}]
    input = competition_input(targets[0])
    assert model.predict_input(input, None) == pytest.approx(base[0])
    assert model.predict_input(input, [[input, 1.0]] * 31) == pytest.approx(adapted[0])


def test_ablation_runner_refits_and_pairs_metrics(tmp_path):
    dataset = synthetic_dataset(80)
    config = RaschExperimentConfig(seeds=(0, 1), groups=("subject_identity", "item_words"), features=SMALL_FEATURES)
    result = run_feature_rasch_experiments(dataset, config, tmp_path, progress=lambda _: None)
    assert set(result.pair_alc.fold_benchmark) == {"train-a", "train-b"}
    assert set(result.pair_alc.baseline) == {"feature_rasch", "feature_rasch_no_update", "rasch_without_subject_identity", "rasch_without_item_words", "constant_0_5", "random_acquisition_beta_binomial"}
    summary, folds = ablation_deltas(result.budget_metrics, result.pair_alc)
    assert len(summary) == 2 and len(folds) == 4
    assert summary.delta_brier_b0.min() > 0  # Both designed signals add real predictive value.
    assert (tmp_path / "ablation_by_benchmark.csv").is_file()
    frozen = result.budget_metrics.query("baseline == 'feature_rasch_no_update'")
    assert frozen.groupby(["benchmark_id", "subject_id", "seed"]).brier.nunique().max() == 1
    zero = result.budget_metrics.query("budget == 0").pivot(index=["benchmark_id", "subject_id", "seed"], columns="baseline", values="brier")
    assert zero.feature_rasch.to_numpy() == pytest.approx(zero.feature_rasch_no_update.to_numpy())


@pytest.mark.parametrize("kwargs", [{"l2": 0}, {"l2": float("nan")}, {"prior_sd": 0}, {"max_iter": 0}])
def test_invalid_configuration_fails(kwargs):
    with pytest.raises(ValueError):
        RaschConfig(**kwargs)
