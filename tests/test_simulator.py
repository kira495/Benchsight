import pandas as pd
import pytest

from benchsight.baselines import ConstantBaseline, EmpiricalMeanBaseline
from benchsight.data import CanonicalDataset
from benchsight.metrics import BUDGETS
from benchsight.simulator import build_protocols, evaluate_baseline


def simulator_dataset() -> CanonicalDataset:
    inputs = []
    responses = []
    for index in range(80):
        input_id = f"input-{index:03d}"
        item_id = f"item-{index:03d}"
        inputs.append(
            {
                "input_id": input_id,
                "benchmark_id": "benchmark",
                "subject_id": "subject",
                "item_id": item_id,
                "normalized_name": "Model",
                "provider": "Provider",
                "interactors": "",
            }
        )
        # Two recorded runs share one prediction and must remain on one side.
        for repeat in range(2):
            responses.append(
                {
                    "response_id": f"response-{index:03d}-{repeat}",
                    "input_id": input_id,
                    "benchmark_id": "benchmark",
                    "subject_id": "subject",
                    "item_id": item_id,
                    "response": float((index + repeat) % 2),
                }
            )
    return CanonicalDataset(
        pd.DataFrame(inputs),
        pd.DataFrame(responses),
        pd.DataFrame([{"benchmark_id": "benchmark", "categorical": True}]),
    )


def test_protocol_is_nested_grouped_and_constant_scores_quarter():
    protocols = build_protocols(simulator_dataset(), seed=7)
    assert len(protocols) == 1
    protocol = protocols[0]
    assert len(protocol.acquisition_items) == 40
    assert len(protocol.evaluation_items) == 40
    assert not set(protocol.acquisition_items) & set(protocol.evaluation_items)
    assert len(protocol.acquisition_labels) == 31
    assert len(protocol.evaluation_responses) == 80

    budget, pairs = evaluate_baseline(
        ConstantBaseline(), protocols, fold_benchmark="benchmark"
    )
    assert tuple(budget["budget"]) == BUDGETS
    assert set(budget["brier"]) == {0.25}
    assert pairs.iloc[0]["brier_alc"] == pytest.approx(0.25)


def test_protocol_is_deterministic_and_empirical_uses_nested_prefixes():
    dataset = simulator_dataset()
    first = build_protocols(dataset, seed=11)[0]
    second = build_protocols(dataset, seed=11)[0]
    other = build_protocols(dataset, seed=12)[0]
    assert first.acquisition_items == second.acquisition_items
    assert first.evaluation_items == second.evaluation_items
    assert first.acquisition_items != other.acquisition_items

    budget, _ = evaluate_baseline(
        EmpiricalMeanBaseline(), [first], fold_benchmark="benchmark"
    )
    assert budget.set_index("budget").loc[0, "labels_acquired"] == 0
    assert budget.set_index("budget").loc[31, "labels_acquired"] == 31
