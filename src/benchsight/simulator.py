"""Offline simulation of the competition's nested-budget protocol."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Iterable

import pandas as pd

from .baselines import AcquiredLabel, Baseline
from .data import CanonicalDataset
from .metrics import BUDGETS, brier_alc, brier_score, calibration_ece


def _rank(seed: int, namespace: str, *parts: object) -> str:
    value = "\x1f".join([str(seed), namespace, *(str(part) for part in parts)])
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class PairProtocol:
    benchmark_id: str
    subject_id: str
    seed: int
    acquisition_items: tuple[str, ...]
    evaluation_items: tuple[str, ...]
    acquisition_labels: tuple[AcquiredLabel, ...]
    evaluation_inputs: tuple[dict[str, object], ...]
    evaluation_responses: pd.DataFrame


def _records_by_input(view: CanonicalDataset) -> dict[str, dict[str, object]]:
    return {
        str(row["input_id"]): row.to_dict()
        for _, row in view.inputs.iterrows()
    }


def build_protocols(
    evaluation: CanonicalDataset,
    *,
    seed: int,
    min_items: int = 80,
    max_labels: int = 31,
) -> list[PairProtocol]:
    """Build deterministic local splits and random acquisition trajectories.

    The official server's private salt cannot be reproduced.  Multiple local
    seeds quantify sensitivity while preserving the documented methodology.
    """

    if min_items < 2:
        raise ValueError("min_items must be at least two")
    if max_labels < 0:
        raise ValueError("max_labels cannot be negative")
    input_records = _records_by_input(evaluation)
    protocols: list[PairProtocol] = []
    pair_columns = ["benchmark_id", "subject_id"]
    grouped = evaluation.responses.groupby(pair_columns, sort=True)
    for (benchmark_id, subject_id), pair_responses in grouped:
        items = sorted(str(value) for value in pair_responses["item_id"].unique())
        if len(items) < min_items:
            continue

        split_order = sorted(
            items,
            key=lambda item: _rank(seed, "split", benchmark_id, subject_id, item),
        )
        acquisition_count = (len(split_order) + 1) // 2
        acquisition_set = set(split_order[:acquisition_count])
        evaluation_set = set(split_order[acquisition_count:])
        acquisition_order = sorted(
            acquisition_set,
            key=lambda item: _rank(seed, "acquisition", benchmark_id, subject_id, item),
        )

        acquired: list[AcquiredLabel] = []
        for item_id in acquisition_order[:max_labels]:
            candidates = pair_responses[pair_responses["item_id"].astype(str).eq(item_id)]
            chosen_index = min(
                candidates.index,
                key=lambda index: _rank(
                    seed,
                    "revealed-response",
                    benchmark_id,
                    subject_id,
                    item_id,
                    candidates.at[index, "response_id"],
                ),
            )
            chosen = candidates.loc[chosen_index]
            acquired.append(
                AcquiredLabel(
                    input=dict(input_records[str(chosen["input_id"])]),
                    outcome=float(chosen["response"]),
                )
            )

        evaluated_responses = pair_responses[
            pair_responses["item_id"].astype(str).isin(evaluation_set)
        ].copy()
        evaluated_input_ids = tuple(
            sorted(str(value) for value in evaluated_responses["input_id"].unique())
        )
        protocols.append(
            PairProtocol(
                benchmark_id=str(benchmark_id),
                subject_id=str(subject_id),
                seed=int(seed),
                acquisition_items=tuple(acquisition_order),
                evaluation_items=tuple(sorted(evaluation_set)),
                acquisition_labels=tuple(acquired),
                evaluation_inputs=tuple(input_records[value] for value in evaluated_input_ids),
                evaluation_responses=evaluated_responses.reset_index(drop=True),
            )
        )
    return protocols


def evaluate_baseline(
    baseline: Baseline,
    protocols: Iterable[PairProtocol],
    *,
    fold_benchmark: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate one fitted baseline at every nested budget."""

    budget_rows: list[dict[str, object]] = []
    pair_rows: list[dict[str, object]] = []
    for protocol in protocols:
        scores: dict[int, float] = {}
        eces: dict[int, float] = {}
        for budget in BUDGETS:
            labels = list(protocol.acquisition_labels[:budget])
            predictions = {
                str(target["input_id"]): float(prediction)
                for target, prediction in zip(
                    protocol.evaluation_inputs,
                    baseline.predict_many(protocol.evaluation_inputs, labels),
                    strict=True,
                )
            }
            if any(not 0.0 <= value <= 1.0 for value in predictions.values()):
                raise ValueError(f"{baseline.name} returned a prediction outside [0, 1]")
            outcomes = protocol.evaluation_responses["response"].astype(float).tolist()
            predicted = [
                predictions[str(input_id)]
                for input_id in protocol.evaluation_responses["input_id"]
            ]
            score = brier_score(outcomes, predicted)
            ece = calibration_ece(outcomes, predicted)
            scores[budget] = score
            eces[budget] = ece
            budget_rows.append(
                {
                    "baseline": baseline.name,
                    "fold_benchmark": fold_benchmark,
                    "benchmark_id": protocol.benchmark_id,
                    "subject_id": protocol.subject_id,
                    "seed": protocol.seed,
                    "budget": budget,
                    "labels_acquired": len(labels),
                    "brier": score,
                    "ece": ece,
                    "unique_evaluation_inputs": len(protocol.evaluation_inputs),
                    "evaluation_items": len(protocol.evaluation_items),
                    "evaluation_responses": len(protocol.evaluation_responses),
                }
            )
        pair_rows.append(
            {
                "baseline": baseline.name,
                "fold_benchmark": fold_benchmark,
                "benchmark_id": protocol.benchmark_id,
                "subject_id": protocol.subject_id,
                "seed": protocol.seed,
                "brier_alc": brier_alc(scores),
                "ece_alc": brier_alc(eces),
                "unique_evaluation_inputs": len(protocol.evaluation_inputs),
                "evaluation_items": len(protocol.evaluation_items),
                "evaluation_responses": len(protocol.evaluation_responses),
            }
        )
    return pd.DataFrame(budget_rows), pd.DataFrame(pair_rows)
