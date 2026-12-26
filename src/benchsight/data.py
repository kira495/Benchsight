"""Canonical loading for the heterogeneous Measurement DB release.

The competition makes one prediction for each distinct visible input and reuses
that prediction for every recorded response with the same input.  This module
therefore keeps two linked tables:

``inputs``
    One row per prediction-distinct subject/item/interactor input, with response
    aggregates for convenient model fitting.

``responses``
    One row per original response outcome, linked to ``inputs`` by ``input_id``.
    Keeping these rows is necessary to reproduce repeated-response scoring.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Iterable, Literal

import pandas as pd


SUBJECT_FIELDS = (
    "normalized_name",
    "provider",
    "release_date",
    "access_date",
    "harness",
    "harness_version",
    "reasoning_effort",
    "subject_features_extra",
)
ITEM_FIELDS = ("item_content", "item_features", "interactors", "benchmark_id")
OutcomeScope = Literal["all", "binary", "categorical"]
RESPONSE_FILENAMES = ("response.parquet", "responses.parquet")


def _response_path(directory: Path) -> Path:
    matches = [directory / name for name in RESPONSE_FILENAMES if (directory / name).is_file()]
    if len(matches) != 1:
        found = ", ".join(path.name for path in matches) or "none"
        raise ValueError(f"{directory}: expected one response table, found {found}")
    return matches[0]


def _string_series(frame: pd.DataFrame, name: str, *, strip: bool = True) -> pd.Series:
    if name not in frame:
        return pd.Series("", index=frame.index, dtype="object")
    result = frame[name].fillna("").astype(str)
    return result.str.strip() if strip else result


def _stable_input_id(values: tuple[str, ...]) -> str:
    payload = json.dumps(values, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def _read_available(path: Path, requested: Iterable[str]) -> pd.DataFrame:
    available = set(pd.read_parquet(path, columns=[]).columns)
    # pandas/pyarrow returns no columns for columns=[] on some versions. Fall
    # back to Parquet metadata without materializing the table.
    if not available:
        import pyarrow.parquet as pq

        available = set(pq.ParquetFile(path).schema_arrow.names)
    return pd.read_parquet(path, columns=[name for name in requested if name in available])


def _aggregate_inputs(inputs: pd.DataFrame, responses: pd.DataFrame) -> pd.DataFrame:
    if responses.empty:
        return inputs.iloc[0:0].assign(
            response_mean=pd.Series(dtype=float),
            response_count=pd.Series(dtype="int64"),
            response_variance=pd.Series(dtype=float),
            response_min=pd.Series(dtype=float),
            response_max=pd.Series(dtype=float),
        )
    aggregates = (
        responses.groupby("input_id", sort=False)["response"]
        .agg(
            response_mean="mean",
            response_count="size",
            response_variance=lambda values: float(values.var(ddof=0)),
            response_min="min",
            response_max="max",
        )
        .reset_index()
    )
    aggregates["response_count"] = aggregates["response_count"].astype("int64")
    return inputs.merge(aggregates, on="input_id", how="inner", validate="one_to_one")


@dataclass(frozen=True)
class CanonicalDataset:
    """Canonical Measurement DB inputs and their original response rows."""

    inputs: pd.DataFrame
    responses: pd.DataFrame
    benchmarks: pd.DataFrame
    stats: dict[str, int | str] = field(default_factory=dict)

    @property
    def benchmark_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self.inputs["benchmark_id"].unique()))

    def select(
        self,
        *,
        benchmark_ids: Iterable[str] | None = None,
        outcome_scope: OutcomeScope = "all",
    ) -> "CanonicalDataset":
        """Return a filtered view and recompute response aggregates.

        ``categorical`` retains all outcomes from benchmarks explicitly marked
        categorical. ``binary`` retains individual rows equal to zero or one,
        including binary portions of mixed benchmarks. ``all`` retains every
        non-missing native outcome, including fractional judge and partial-credit
        scores.
        """

        if outcome_scope not in {"all", "binary", "categorical"}:
            raise ValueError(f"Unknown outcome scope: {outcome_scope}")

        responses = self.responses
        if benchmark_ids is not None:
            wanted = {str(value) for value in benchmark_ids}
            responses = responses[responses["benchmark_id"].isin(wanted)]

        if outcome_scope == "binary":
            responses = responses[responses["response"].isin([0.0, 1.0])]
        elif outcome_scope == "categorical":
            categorical_ids = set(
                self.benchmarks.loc[self.benchmarks["categorical"], "benchmark_id"]
            )
            responses = responses[responses["benchmark_id"].isin(categorical_ids)]

        responses = responses.reset_index(drop=True)
        active_ids = responses["input_id"].drop_duplicates()
        inputs = self.inputs[self.inputs["input_id"].isin(active_ids)].copy()
        aggregate_columns = [
            "response_mean",
            "response_count",
            "response_variance",
            "response_min",
            "response_max",
        ]
        inputs = inputs.drop(columns=[c for c in aggregate_columns if c in inputs])
        inputs = _aggregate_inputs(inputs, responses).reset_index(drop=True)
        benchmark_table = self.benchmarks[
            self.benchmarks["benchmark_id"].isin(inputs["benchmark_id"].unique())
        ].reset_index(drop=True)
        stats = dict(self.stats)
        stats.update(
            selected_inputs=int(len(inputs)),
            selected_responses=int(len(responses)),
            selected_benchmarks=int(inputs["benchmark_id"].nunique()),
        )
        return CanonicalDataset(inputs, responses, benchmark_table, stats)


def _load_collection(directory: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, int]:
    benchmarks = _read_available(
        directory / "benchmarks.parquet",
        ["benchmark_id", "name", "response_type", "response_scale", "categorical"],
    )
    items = _read_available(
        directory / "items.parquet",
        ["item_id", "benchmark_id", "content", "item_features"],
    )
    subjects = _read_available(
        directory / "subjects.parquet", ["subject_id", *SUBJECT_FIELDS]
    )
    responses = _read_available(
        _response_path(directory),
        [
            "response_id",
            "subject_id",
            "item_id",
            "benchmark_id",
            "trial",
            "test_condition",
            "interactors",
            "response",
        ],
    )

    required = {
        "benchmarks": (benchmarks, {"benchmark_id"}),
        "items": (items, {"item_id", "benchmark_id", "content"}),
        "subjects": (subjects, {"subject_id"}),
        "responses": (responses, {"subject_id", "item_id", "benchmark_id", "response"}),
    }
    for label, (frame, columns) in required.items():
        missing = columns - set(frame.columns)
        if missing:
            raise ValueError(f"{directory}/{label}: missing columns {sorted(missing)}")

    collection = directory.name
    benchmarks = benchmarks.copy()
    benchmarks["collection"] = collection
    benchmarks["benchmark_id"] = _string_series(benchmarks, "benchmark_id")
    benchmarks["name"] = _string_series(benchmarks, "name")
    benchmarks["response_type"] = _string_series(benchmarks, "response_type")
    benchmarks["response_scale"] = _string_series(benchmarks, "response_scale")
    if "categorical" not in benchmarks:
        benchmarks["categorical"] = False
    benchmarks["categorical"] = benchmarks["categorical"].fillna(False).astype(bool)

    items = items.copy()
    items["item_id"] = _string_series(items, "item_id")
    items["benchmark_id"] = _string_series(items, "benchmark_id")
    items["item_content"] = _string_series(items, "content", strip=False)
    items["item_features"] = _string_series(items, "item_features")
    items = items[["item_id", "benchmark_id", "item_content", "item_features"]]
    if items["item_id"].duplicated().any():
        raise ValueError(f"{directory}: duplicate item_id values")

    subjects = subjects.copy()
    subjects["subject_id"] = _string_series(subjects, "subject_id")
    for name in SUBJECT_FIELDS:
        subjects[name] = _string_series(subjects, name)
    subjects = subjects[["subject_id", *SUBJECT_FIELDS]]
    if subjects["subject_id"].duplicated().any():
        raise ValueError(f"{directory}: duplicate subject_id values")

    responses = responses.copy()
    responses["collection"] = collection
    for name in ("subject_id", "item_id", "benchmark_id", "interactors", "test_condition"):
        responses[name] = _string_series(responses, name)
    responses["response"] = pd.to_numeric(responses["response"], errors="coerce")
    missing_responses = int(responses["response"].isna().sum())
    responses = responses[responses["response"].notna()].copy()
    if not responses["response"].between(0.0, 1.0).all():
        raise ValueError(f"{directory}: response values outside [0, 1]")
    if "trial" not in responses:
        responses["trial"] = 1
    responses["trial"] = pd.to_numeric(responses["trial"], errors="coerce").fillna(1).astype(int)
    if "response_id" not in responses:
        responses["response_id"] = [f"{collection}:row:{i}" for i in responses.index]
    else:
        generated = pd.Series(
            [f"{collection}:row:{i}" for i in responses.index], index=responses.index
        )
        raw_ids = _string_series(responses, "response_id")
        responses["response_id"] = raw_ids.mask(raw_ids.eq(""), generated)

    known_items = set(items["item_id"])
    known_subjects = set(subjects["subject_id"])
    if not responses["item_id"].isin(known_items).all():
        raise ValueError(f"{directory}: response rows reference unknown items")
    if not responses["subject_id"].isin(known_subjects).all():
        raise ValueError(f"{directory}: response rows reference unknown subjects")

    key_columns = ["collection", "benchmark_id", "subject_id", "item_id", "interactors"]
    inputs = responses[key_columns].drop_duplicates().reset_index(drop=True)
    inputs["input_id"] = [
        _stable_input_id(tuple(str(row[name]) for name in key_columns))
        for _, row in inputs.iterrows()
    ]
    if inputs["input_id"].duplicated().any():
        raise ValueError(f"{directory}: canonical input hash collision")
    inputs = inputs.merge(subjects, on="subject_id", how="left", validate="many_to_one")
    inputs = inputs.merge(
        items, on=["item_id", "benchmark_id"], how="left", validate="many_to_one"
    )
    if inputs["item_content"].isna().any():
        raise ValueError(f"{directory}: could not join canonical item content")

    responses = responses.merge(
        inputs[[*key_columns, "input_id"]],
        on=key_columns,
        how="left",
        validate="many_to_one",
    )
    responses = responses[
        [
            "response_id",
            "input_id",
            "collection",
            "benchmark_id",
            "subject_id",
            "item_id",
            "interactors",
            "trial",
            "test_condition",
            "response",
        ]
    ]
    inputs = _aggregate_inputs(inputs, responses)
    return inputs, responses, benchmarks, missing_responses


def load_measurement_db(data_root: Path | str) -> CanonicalDataset:
    """Load all complete benchmark collections beneath ``data_root``."""

    root = Path(data_root)
    if not root.is_dir():
        raise ValueError(f"Measurement DB directory does not exist: {root}")
    directories = [
        directory
        for directory in sorted(root.iterdir())
        if directory.is_dir()
        and (directory / "benchmarks.parquet").is_file()
        and (directory / "items.parquet").is_file()
        and (directory / "subjects.parquet").is_file()
    ]
    if not directories:
        raise ValueError(f"No complete benchmark collections found beneath {root}")

    input_frames: list[pd.DataFrame] = []
    response_frames: list[pd.DataFrame] = []
    benchmark_frames: list[pd.DataFrame] = []
    missing_responses = 0
    for directory in directories:
        inputs, responses, benchmarks, missing = _load_collection(directory)
        input_frames.append(inputs)
        response_frames.append(responses)
        benchmark_frames.append(benchmarks)
        missing_responses += missing

    inputs = pd.concat(input_frames, ignore_index=True)
    responses = pd.concat(response_frames, ignore_index=True)
    benchmarks = pd.concat(benchmark_frames, ignore_index=True)
    if inputs["input_id"].duplicated().any():
        raise ValueError("Canonical input IDs are not globally unique")
    stats: dict[str, int | str] = {
        "data_root": str(root.resolve()),
        "collections": len(directories),
        "benchmarks": int(benchmarks["benchmark_id"].nunique()),
        "inputs": int(len(inputs)),
        "responses": int(len(responses)),
        "missing_responses_dropped": missing_responses,
    }
    revision_path = root.parent / f"{root.name}.REVISION"
    if revision_path.is_file():
        stats["revision"] = revision_path.read_text(encoding="utf-8").strip()
    return CanonicalDataset(inputs, responses, benchmarks, stats)
