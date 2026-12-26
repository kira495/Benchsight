"""Information-specific partitions and small outcome-blind feature additions."""
from collections import OrderedDict
from functools import lru_cache
import math
import re

import numpy as np
from scipy import sparse
from sklearn.feature_extraction import DictVectorizer

from .data import SUBJECT_FIELDS
from .features import (
    EncodedBlock, FeatureConfig, GROUP_FIELDS, RaschFeatures, clean,
    parse_metadata, structured_features,
)
from .rasch import FeatureRaschModel


PARENTS = {
    "subject_identity": ("subject_names", "subject_family", "subject_size", "subject_morphology"),
    "subject_config": ("subject_harness", "subject_reasoning", "subject_sampling"),
    "subject_time": ("subject_calendar", "subject_age"),
    "item_structure": ("item_length", "item_format", "item_cues"),
    "item_semantic": ("item_semantic_first", "item_semantic_mean", "item_semantic_last"),
}
FINE_GROUPS = tuple(g for children in PARENTS.values() for g in children)
FINE_PARENT = {g: parent for parent, children in PARENTS.items() for g in children}
ADDITIONS = ("item_visual", "item_actions", "item_language")
INTERACTION = "subject_task_interaction"
TASK_NAMES = ("code", "math", "web", "document", "image", "url",
              "code_fence", "long_text", "short_text")


def column_groups(parent, block, width):
    if parent == "item_semantic":
        if width != 1152:
            raise ValueError("Expected first/mean/last 384-dimensional vectors")
        return {g: np.arange(i*384, (i+1)*384) for i, g in enumerate(PARENTS[parent])}
    names = list(block.encoder.get_feature_names_out())
    groups = {g: [] for g in PARENTS[parent]}
    for index, name in enumerate(names):
        if parent == "subject_identity":
            if name.startswith(("name=", "alias=", "model_config=")):
                group = "subject_names"
            elif name.startswith(("provider=", "family=")):
                group = "subject_family"
            elif name in ("size_missing", "log_parameters_b"):
                group = "subject_size"
            else:
                raise ValueError(f"Unpartitioned identity feature: {name}")
        elif parent == "subject_config":
            if name.startswith(("harness=", "version=", "config/harness", "config/scaffold",
                                "config/agent", "config/tool_use")):
                group = "subject_harness"
            elif name.startswith(("config/temperature", "config/top_p")):
                group = "subject_sampling"
            else:
                group = "subject_reasoning"
        elif parent == "subject_time":
            group = "subject_age" if name.startswith("age_") else "subject_calendar"
        elif parent == "item_structure":
            if name in ("missing", "log_chars", "log_words_sample", "log_lines_sample", "truncated"):
                group = "item_length"
            elif name.startswith("hint/"):
                group = "item_cues"
            else:
                group = "item_format"
        groups[group].append(index)
    if parent == "subject_identity":
        groups["subject_morphology"].extend(range(len(names), width))
    flattened = sorted(i for values in groups.values() for i in values)
    if flattened != list(range(width)):
        raise ValueError(f"Partition must cover each {parent} column exactly once")
    return {g: np.asarray(v, dtype=int) for g, v in groups.items()}


@lru_cache(maxsize=4096)
def task_vector(text):
    values = structured_features("item_structure", (text,))
    return np.asarray(
        [values[f"hint/{name}"] for name in TASK_NAMES[:6]] +
        [float(values["code_fences"] > 0), float(len(text) > 8192), float(len(text) < 2000)],
        dtype=float,
    )


@lru_cache(maxsize=4096)
def requirement_features(text, group):
    # Full-text cheap counts; unlike E5 windows, no middle section is skipped.
    patterns = {
        "item_visual": {
            "visual_reference": r"\b(?:figure|fig\.|image|diagram|screenshot|chart|table)\s*(?:\d|above|below|shows?|provided)",
            "visual_action": r"\b(?:read|extract|identify|describe|interpret|shown|visible)\b.{0,60}\b(?:image|figure|screenshot|chart|table)\b",
            "ocr": r"\b(?:ocr|scanned|optical character|pdf)\b",
            "markdown_image": r"!\[[^\]\n]*\]\(",
            "image_file": r"\.(?:png|jpg|jpeg|svg|webp)\b",
        },
        "item_actions": {
            "navigation": r"\b(?:click|select|navigate|scroll|search|filter|submit|enter|choose)\b",
            "constraints": r"\b(?:must|exactly|only|without|at least|at most|ensure|required|requirement)\b",
            "numbered_steps": r"(?m)^\s*\d+[.)]\s+",
            "environment": r"\b(?:repository|dependency|dependencies|package|file|path|directory|environment)\b",
            "testing": r"\b(?:test|tests|assert|assertion|expected|regression|reproduce|traceback)\b",
            "code_action": r"\b(?:implement|modify|fix|refactor|compile|build|install|execute)\b",
        },
    }
    return {
        name: math.log1p(min(len(re.findall(pattern, text, re.I)), 10000))/6
        for name, pattern in patterns[group].items()
    }


def subject_vector(record):
    return _subject_vector(tuple(clean(record.get(f)) for f in SUBJECT_FIELDS))


@lru_cache(maxsize=512)
def _subject_vector(values):
    record = dict(zip(SUBJECT_FIELDS, values))
    identity = structured_features("subject_identity", tuple(
        clean(record.get(f)) for f in GROUP_FIELDS["subject_identity"]))
    time = structured_features("subject_time", tuple(
        clean(record.get(f)) for f in GROUP_FIELDS["subject_time"]))
    harness = clean(record.get("harness")).lower()
    return np.asarray([
        identity["log_parameters_b"], time["release_years"], time["age_years"],
        float(bool(clean(record.get("reasoning_effort")))),
        float("agentless" in harness), float("swe-agent" in harness or "swe_agent" in harness),
        float("openhands" in harness),
    ])


def fields_for(group):
    if group in FINE_PARENT:
        return GROUP_FIELDS[FINE_PARENT[group]]
    if group == INTERACTION:
        return (*SUBJECT_FIELDS, "item_content")
    return ("item_features",) if group == "item_language" else ("item_content",)


class AdditionalBlock:
    def __init__(self, group):
        self.group, self.encoder = group, None

    def encode(self, records, *, fit=False):
        unique = {}
        indices = [unique.setdefault(tuple(clean(r.get(f)) for f in fields_for(self.group)), len(unique))
                   for r in records]
        if self.group == "item_language":
            rows = []
            for (metadata,) in unique:
                values = parse_metadata(metadata)
                value = values.get("language", values.get("lang", "")).lower()
                rows.append({"language": value or "<missing>", "missing": float(not value)})
        else:
            rows = [requirement_features(text, self.group) for (text,) in unique]
        if fit:
            self.encoder = DictVectorizer(sparse=True).fit(rows)
        return EncodedBlock(sparse.csr_matrix(self.encoder.transform(rows)), np.asarray(indices, dtype=int))


class InteractionBlock:
    def __init__(self):
        self.subject_mean = self.subject_sd = self.task_mean = self.task_sd = None

    def encode(self, records, *, fit=False, weights=None):
        unique, examples = {}, []
        indices = []
        for record in records:
            key = tuple(clean(record.get(f)) for f in fields_for(INTERACTION))
            if key not in unique:
                unique[key] = len(unique)
                examples.append(record)
            indices.append(unique[key])
        indices = np.asarray(indices, dtype=int)
        if not examples:
            return EncodedBlock(sparse.csr_matrix((0, 63)), indices)
        subjects = np.asarray([subject_vector(r) for r in examples])
        tasks = np.asarray([task_vector(clean(r.get("item_content"))) for r in examples])
        if fit:
            w = np.ones(len(records))/len(records) if weights is None else np.asarray(weights)/sum(weights)
            unique_w = np.bincount(indices, weights=w, minlength=len(examples))
            self.subject_mean = unique_w @ subjects
            self.task_mean = unique_w @ tasks
            self.subject_sd = np.maximum(np.sqrt(unique_w @ ((subjects-self.subject_mean)**2)), .1)
            self.task_sd = np.maximum(np.sqrt(unique_w @ ((tasks-self.task_mean)**2)), .1)
        if self.subject_mean is None:
            raise RuntimeError("Fit interaction scaling on training data first")
        a = np.clip((subjects-self.subject_mean)/self.subject_sd, -3, 3)
        t = np.clip((tasks-self.task_mean)/self.task_sd, -3, 3)
        values = np.einsum("ij,ik->ijk", a, t).reshape(len(examples), 63)
        return EncodedBlock(sparse.csr_matrix(values), indices)


class RefinedFeatures:
    groups = (*FINE_GROUPS, *ADDITIONS, INTERACTION)

    def __init__(self, config=FeatureConfig()):
        self.config = config
        self.parent = RaschFeatures(tuple(PARENTS), config)
        self.columns = {}
        self.additions = {g: AdditionalBlock(g) for g in ADDITIONS}
        self.interaction = InteractionBlock()

    def fit_transform(self, records, weights=None, reused=None):
        if reused is None:
            encoded = self.parent.fit_transform(records)
        else:
            self.parent, encoded = reused
        for parent in PARENTS:
            for group, columns in column_groups(parent, self.parent.blocks[parent],
                                                encoded[parent].matrix.shape[1]).items():
                self.columns[group] = columns
        result = self._partition(encoded, FINE_GROUPS)
        result.update({g: b.encode(records, fit=True) for g, b in self.additions.items()})
        result[INTERACTION] = self.interaction.encode(records, fit=True, weights=weights)
        return result

    def _partition(self, encoded, groups):
        return {
            g: EncodedBlock(encoded[FINE_PARENT[g]].matrix[:, self.columns[g]],
                            encoded[FINE_PARENT[g]].row_indices)
            for g in groups
        }

    def transform(self, records, groups=None):
        groups = self.groups if groups is None else groups
        children = tuple(g for g in groups if g in FINE_PARENT)
        parents = tuple(dict.fromkeys(FINE_PARENT[g] for g in children))
        encoded = self.parent.transform(records, groups=parents)
        result = self._partition(encoded, children)
        result.update({g: self.additions[g].encode(records) for g in groups if g in ADDITIONS})
        if INTERACTION in groups:
            result[INTERACTION] = self.interaction.encode(records)
        return result


class RefinedRaschModel(FeatureRaschModel):
    def __init__(self, *, groups=FINE_GROUPS, **kwargs):
        super().__init__(groups=(), **kwargs)
        self.groups = tuple(groups)
        self.features = RefinedFeatures(self.feature_config)

    def fit(self, training):
        from .rasch import training_targets
        _, weights = training_targets(training)
        features = RefinedFeatures(self.feature_config)
        encoded = features.fit_transform(training.inputs.to_dict("records"), weights)
        return self.fit_encoded(training, features, encoded)

    def base_logits(self, targets):
        if not self.fit_diagnostics_:
            raise RuntimeError("Fit the refined model first")
        records = list(targets)
        logits = np.full(len(records), self.intercept_)
        # Group-level pure-feature caches also make single-item public inference
        # cheap without retaining acquired outcomes.
        for group in self.groups:
            keys = [tuple(clean(r.get(f)) for f in fields_for(group)) for r in records]
            cache = self._group_cache.setdefault(group, OrderedDict())
            missing = {key: row for key, row in zip(keys, records) if key not in cache}
            fresh = {}
            if missing:
                block = self.features.transform(list(missing.values()), groups=(group,))[group]
                values = np.asarray(block.matrix @ self.coef_[group]).ravel()[block.row_indices]
                fresh = dict(zip(missing, map(float, values)))
            values = np.asarray([fresh[k] if k in fresh else cache[k] for k in keys])
            logits += (1 if group.startswith("subject_") else -1)*values
            for key, value in zip(keys, values):
                cache[key] = float(value)
                cache.move_to_end(key)
                if len(cache) > 8192:
                    cache.popitem(last=False)
        return logits

    def cache_encoded(self, records, encoded):
        for group in self.groups:
            block = encoded[group]
            values = np.asarray(block.matrix @ self.coef_[group]).ravel()
            cache = self._group_cache.setdefault(group, OrderedDict())
            for row, index in zip(records, block.row_indices):
                cache[tuple(clean(row.get(f)) for f in fields_for(group))] = float(values[index])
                if len(cache) > 8192:
                    cache.popitem(last=False)
