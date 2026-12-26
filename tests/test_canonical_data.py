from pathlib import Path

import pandas as pd
import pytest

from benchsight.data import ITEM_FIELDS, SUBJECT_FIELDS, load_measurement_db


def write_collection(
    root: Path,
    *,
    name: str,
    categorical: bool,
    outcomes: list[float | None],
) -> Path:
    directory = root / name
    directory.mkdir()
    pd.DataFrame(
        [
            {
                "benchmark_id": name,
                "name": name,
                "response_type": "binary" if categorical else "fraction",
                "response_scale": "{0, 1}" if categorical else "[0, 1]",
                "categorical": categorical,
            }
        ]
    ).to_parquet(directory / "benchmarks.parquet", index=False)
    pd.DataFrame(
        [
            {
                "item_id": "item-1",
                "benchmark_id": name,
                "content": "  Preserve content whitespace  ",
                "item_features": None,
            }
        ]
    ).to_parquet(directory / "items.parquet", index=False)
    pd.DataFrame(
        [
            {
                "subject_id": "subject-1",
                "normalized_name": "Example 1",
                "provider": " Example Org ",
            }
        ]
    ).to_parquet(directory / "subjects.parquet", index=False)
    pd.DataFrame(
        [
            {
                "response_id": f"response-{index}",
                "subject_id": "subject-1",
                "item_id": "item-1",
                "benchmark_id": name,
                "trial": index + 1,
                "test_condition": f"condition-{index}",
                "interactors": None,
                "response": outcome,
            }
            for index, outcome in enumerate(outcomes)
        ]
    ).to_parquet(directory / "responses.parquet", index=False)
    return directory


def test_loader_preserves_native_outcomes_and_aggregates_visible_inputs(tmp_path):
    write_collection(tmp_path, name="binary", categorical=True, outcomes=[0, 1])
    write_collection(tmp_path, name="fractional", categorical=False, outcomes=[0.4, 0.8, None])

    dataset = load_measurement_db(tmp_path)

    assert dataset.stats["responses"] == 4
    assert dataset.stats["missing_responses_dropped"] == 1
    assert len(dataset.inputs) == 2
    fractional = dataset.inputs.loc[dataset.inputs["benchmark_id"].eq("fractional")].iloc[0]
    assert fractional["response_mean"] == pytest.approx(0.6)
    assert fractional["response_count"] == 2
    assert fractional["response_variance"] == pytest.approx(0.04)
    assert fractional["item_content"] == "  Preserve content whitespace  "
    assert fractional["item_features"] == ""
    assert fractional["provider"] == "Example Org"
    assert all(field in dataset.inputs for field in SUBJECT_FIELDS + ITEM_FIELDS)

    categorical = dataset.select(outcome_scope="categorical")
    assert categorical.benchmark_ids == ("binary",)
    assert len(categorical.responses) == 2
    binary_rows = dataset.select(outcome_scope="binary")
    assert binary_rows.benchmark_ids == ("binary",)
