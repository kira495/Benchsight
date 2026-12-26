"""Read a completed study after unrelated new modules have been added.

Every originally recorded source file, library version, configuration and data
fingerprint must still match. Extra modules are not part of the historical
study's dependency set and must not rewrite its provenance or cache keys.
"""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from benchsight.rasch_study import digest


def restore_historical_study(cls, dataset, output, config, *, progress=lambda _: None):
    root = Path(output)
    manifest = json.loads((root/"manifest.json").read_text())
    package = Path(__file__).resolve().parents[1]/"src/benchsight"
    for name, expected in manifest["source"].items():
        assert hashlib.sha256((package/name).read_bytes()).hexdigest() == expected, name
    assert digest(asdict(config)) == digest(manifest["config"]), "Historical configuration changed"
    assert manifest["versions"] == {m.__name__: m.__version__ for m in (np, pd, joblib)}
    fingerprints = {}
    for benchmark in dataset.benchmark_ids:
        h = hashlib.sha256()
        for frame in (dataset.inputs, dataset.responses, dataset.benchmarks):
            h.update(pd.util.hash_pandas_object(frame[frame.benchmark_id.eq(benchmark)], index=False).values.tobytes())
        fingerprints[benchmark] = h.hexdigest()
    assert fingerprints == manifest["data"], "Historical data changed"
    assert dataset.stats.get("revision") == manifest["revision"]
    study = cls.__new__(cls)
    study.dataset, study.output, study.config, study.progress = dataset, root, config, progress
    study.categorical = tuple(sorted(dataset.benchmarks.loc[dataset.benchmarks.categorical, "benchmark_id"]))
    study.all_ids = dataset.benchmark_ids
    study.fingerprints, study.manifest = fingerprints, manifest
    study.code_hash = digest(manifest["source"])
    study._features_key = study._features_value = None
    study._protocols, study._logits, study._calibrations, study._difficulty_means = {}, {}, {}, {}
    return study
