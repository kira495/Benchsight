"""Shared-item, split-half subject-by-task residual checks (exploratory gate)."""
import hashlib
import itertools
import json

import numpy as np
import pandas as pd

from .features import clean
from .refined_features import TASK_NAMES, task_vector


GATE_THRESHOLDS = {
    "items_per_side_per_half": 5,
    "minimum_absolute_contrast": .05,
    "minimum_pairs": 20,
    "minimum_subjects": 5,
    "replication_fraction": .65,
}


def matched_residual_contrasts(inputs, logits):
    """Only identical visible item fields can match; anonymous item IDs cannot."""
    from scipy.special import expit
    if len(inputs) != len(logits):
        raise ValueError("Input/logit mismatch")
    rows, descriptors = [], {}
    for record, p in zip(inputs.to_dict("records"), expit(logits)):
        fields = tuple(clean(record.get(f)) for f in ("item_content", "item_features", "interactors"))
        key = hashlib.sha256(json.dumps(fields, ensure_ascii=False).encode()).hexdigest()
        descriptors.setdefault(key, task_vector(fields[0]))
        rows.append({"subject_id": record["subject_id"], "item_key": key,
                     "weighted_residual": (float(record["response_mean"])-p)*float(record["response_count"]),
                     "count": float(record["response_count"])})
    aggregated = pd.DataFrame(rows).groupby(["item_key", "subject_id"]).sum()
    aggregated["residual"] = aggregated.weighted_residual/aggregated["count"]
    pivot = aggregated.residual.unstack("subject_id")
    tags = np.asarray([descriptors[k] for k in pivot.index], dtype=bool)
    halves = np.asarray([int(k[:8], 16) % 2 for k in pivot.index])
    matrix = pivot.to_numpy()
    results = []
    threshold = GATE_THRESHOLDS
    for i, j in itertools.combinations(range(matrix.shape[1]), 2):
        common = np.isfinite(matrix[:, i]) & np.isfinite(matrix[:, j])
        if common.sum() < 4*threshold["items_per_side_per_half"]:
            continue
        difference = matrix[:, i]-matrix[:, j]
        for column, descriptor in enumerate(TASK_NAMES):
            values, counts = [], []
            for half in (0, 1):
                positive = common & (halves == half) & tags[:, column]
                negative = common & (halves == half) & ~tags[:, column]
                counts.extend([int(positive.sum()), int(negative.sum())])
                values.append(float(difference[positive].mean()-difference[negative].mean())
                              if positive.any() and negative.any() else np.nan)
            if min(counts) < threshold["items_per_side_per_half"]:
                continue
            replicated = (values[0]*values[1] > 0 and
                          min(abs(v) for v in values) >= threshold["minimum_absolute_contrast"])
            results.append({
                "subject_a": str(pivot.columns[i]), "subject_b": str(pivot.columns[j]),
                "descriptor": descriptor, "half0_contrast": values[0], "half1_contrast": values[1],
                "half0_tag": counts[0], "half0_other": counts[1],
                "half1_tag": counts[2], "half1_other": counts[3],
                "replicated": bool(replicated),
            })
    return pd.DataFrame(results, columns=[
        "subject_a", "subject_b", "descriptor", "half0_contrast", "half1_contrast",
        "half0_tag", "half0_other", "half1_tag", "half1_other", "replicated",
    ])


def summarize_gate(contrasts):
    rows = []
    for descriptor in TASK_NAMES:
        data = contrasts[contrasts.descriptor.eq(descriptor)]
        subjects = set(data.subject_a) | set(data.subject_b)
        fraction = float(data.replicated.mean()) if len(data) else 0.
        opened = (len(data) >= GATE_THRESHOLDS["minimum_pairs"] and
                  len(subjects) >= GATE_THRESHOLDS["minimum_subjects"] and
                  fraction >= GATE_THRESHOLDS["replication_fraction"])
        rows.append({"descriptor": descriptor, "eligible_pairs": len(data),
                     "subjects": len(subjects), "replication_fraction": fraction,
                     "opens_gate": bool(opened)})
    return rows
