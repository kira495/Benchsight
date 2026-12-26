import pandas as pd
import pytest

from benchsight.baselines import (
    AcquiredLabel,
    BetaBinomialBaseline,
    ConstantBaseline,
    EmpiricalMeanBaseline,
    GlobalMeanBaseline,
    LogitOffsetBaseline,
    SubjectMeanBaseline,
)
from benchsight.data import CanonicalDataset


def training_dataset() -> CanonicalDataset:
    inputs = pd.DataFrame(
        [
            {
                "input_id": "a",
                "benchmark_id": "b1",
                "subject_id": "s1",
                "item_id": "i1",
                "normalized_name": "Known Model",
                "provider": "Known Org",
                "response_mean": 1.0,
                "response_count": 1,
            },
            {
                "input_id": "b",
                "benchmark_id": "b2",
                "subject_id": "s2",
                "item_id": "i2",
                "normalized_name": "Known Model",
                "provider": "Known Org",
                "response_mean": 0.5,
                "response_count": 2,
            },
        ]
    )
    responses = pd.DataFrame(
        [
            {"input_id": "a", "benchmark_id": "b1", "subject_id": "s1", "item_id": "i1", "response": 1.0},
            {"input_id": "b", "benchmark_id": "b2", "subject_id": "s2", "item_id": "i2", "response": 0.0},
            {"input_id": "b", "benchmark_id": "b2", "subject_id": "s2", "item_id": "i2", "response": 1.0},
        ]
    )
    benchmarks = pd.DataFrame(
        [
            {"benchmark_id": "b1", "categorical": True},
            {"benchmark_id": "b2", "categorical": True},
        ]
    )
    return CanonicalDataset(inputs, responses, benchmarks)


def test_mean_baselines_and_adaptation():
    training = training_dataset()
    target = {
        "benchmark_id": "heldout",
        "subject_id": "target-subject",
        "normalized_name": "Known Model",
        "provider": "Known Org",
    }
    labels = [AcquiredLabel(target, 1.0)]

    assert ConstantBaseline().predict(target, labels) == 0.5
    assert GlobalMeanBaseline().fit(training).predict(target, []) == pytest.approx(0.75)
    assert SubjectMeanBaseline().fit(training).predict(target, []) == pytest.approx(0.75)
    assert EmpiricalMeanBaseline().predict(target, []) == 0.5
    assert EmpiricalMeanBaseline().predict(target, labels) == 1.0
    assert BetaBinomialBaseline(concentration=2).fit(training).predict(target, labels) == pytest.approx(5 / 6)

    offset = LogitOffsetBaseline(prior_sd=1).fit(training)
    assert offset.predict(target, []) == pytest.approx(0.75)
    assert offset.predict(target, labels) > 0.75
