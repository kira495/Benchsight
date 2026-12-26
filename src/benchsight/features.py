"""Bounded, outcome-blind feature groups for an additive Rasch predictor.

Each block is fitted on unique *visible feature values* in the training fold.
Its sparse matrix is stored once, with row indices into the response inputs.
This avoids replicating the same long item vector for every subject/trial.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from functools import lru_cache
import json
import math
import re
from typing import Iterable

import numpy as np
from scipy import sparse
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer

from .baselines import model_family


FEATURE_GROUPS = (
    "subject_identity", "subject_config", "subject_time",
    "item_words", "item_chars", "item_structure", "item_metadata",
)
GROUP_FIELDS = {
    "subject_identity": ("normalized_name", "provider", "subject_features_extra"),
    "subject_config": ("harness", "harness_version", "reasoning_effort", "subject_features_extra"),
    "subject_time": ("release_date", "access_date"),
    "item_words": ("item_content",),
    "item_chars": ("item_content",),
    "item_structure": ("item_content",),
    "item_metadata": ("item_features", "interactors"),
    "item_semantic": ("item_content",),
}
ITEM_METADATA_KEYS = frozenset({
    "lang", "language", "domain", "topic", "category", "task_type",
    "modality", "website", "tools", "tool", "tool_name",
})
CONFIG_KEYS = frozenset({
    "temperature", "top_p", "max_tokens", "max_output_tokens", "max_steps",
    "reasoning_effort", "reasoning_budget", "thinking_budget", "scaffold",
    "agent", "harness", "tool_use",
})


@lru_cache(maxsize=512)
def _strip_long_text(value: str) -> str:
    # Identical 100k-character tasks recur across subjects and budgets. Reuse
    # the normalized string (and its cached hash); eviction cannot affect values.
    return value.strip()


def clean(value: object) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    text = str(value)
    return _strip_long_text(text) if len(text) > 8192 else text.strip()


def bounded_text(text: str, max_chars: int) -> str:
    """Preserve the instruction and ending of a long task deterministically."""
    if len(text) <= max_chars:
        return text
    head = max_chars // 2
    return text[:head] + "\n" + text[-(max_chars - head - 1):]


def parse_metadata(value: str) -> dict[str, str]:
    """Parse flat JSON or the DB's key=value;key=value representation."""
    value = bounded_text(value, 8192)
    try:
        parsed = json.loads(value)
    except (ValueError, TypeError):
        parsed = None
    if isinstance(parsed, dict):
        return {
            str(k).strip().lower(): clean(v)[:512]
            for k, v in parsed.items()
            if isinstance(v, (str, int, float, bool)) or v is None
        }
    return {
        key.strip().lower(): val.strip()[:512]
        for part in value.split(";") if "=" in part
        for key, val in [part.split("=", 1)]
    }


def _category(result: dict, key: str, value: str) -> None:
    result[key] = value.lower()[:256] if value else "<missing>"


def _date(value: str) -> date | None:
    try:
        return date.fromisoformat(value[:10])
    except ValueError:
        return None


def structured_features(group: str, values: tuple[str, ...]) -> dict[str, float | str]:
    result: dict[str, float | str] = {}
    if group == "subject_identity":
        name, provider, extra = values
        parsed = parse_metadata(extra)
        alias = parsed.get("source_model_name", "")
        config = parsed.get("model_config", "")
        for key, value in (("name", name), ("provider", provider),
                           ("family", model_family(name or alias or config, provider)),
                           ("alias", alias), ("model_config", config)):
            _category(result, key, value)
        # Only explicitly reported parameter sizes; never infer proprietary sizes.
        size = re.search(r"(?<![\w.])(\d+(?:\.\d+)?)\s*b\b", name.lower())
        result["size_missing"] = float(size is None)
        result["log_parameters_b"] = math.log1p(float(size[1])) / 7 if size else 0.0
    elif group == "subject_config":
        harness, version, effort, extra = values
        for key, value in (("harness", harness), ("version", version), ("effort", effort)):
            _category(result, key, value)
        parsed = parse_metadata(extra)
        for key in sorted(CONFIG_KEYS):
            value = parsed.get(key, "")
            try:
                number = float(value)
            except ValueError:
                number = math.nan
            if value and math.isfinite(number):
                result[f"config/{key}/number"] = math.copysign(math.log1p(min(abs(number), 1e7)), number) / 16
            else:
                _category(result, f"config/{key}", value)
    elif group == "subject_time":
        release, access = map(_date, values)
        origin = date(2020, 1, 1)
        for key, value in (("release", release), ("access", access)):
            result[f"{key}_missing"] = float(value is None)
            result[f"{key}_years"] = float(np.clip((value - origin).days / 365.25, -10, 20)) / 10 if value else 0.0
        result["age_missing"] = float(release is None or access is None)
        result["age_years"] = float(np.clip((access - release).days / 365.25, -5, 10)) / 5 if release and access else 0.0
    elif group == "item_structure":
        original = values[0]
        text = bounded_text(original, 8192)
        lower = text.lower()
        length = max(len(text), 1)
        result.update({
            "missing": float(not original),
            "log_chars": math.log1p(len(original)) / 12,
            "log_words_sample": math.log1p(len(text.split())) / 9,
            "log_lines_sample": math.log1p(text.count("\n")) / 7,
            "truncated": float(len(original) > 8192),
            "digit_fraction": sum(c.isdigit() for c in text) / length,
            "non_ascii_fraction": sum(ord(c) > 127 for c in text) / length,
            "symbol_fraction": sum(c in "{}[]\\$=<>;" for c in text) / length,
            "code_fences": math.log1p(text.count("```")) / 5,
            "math_markers": math.log1p(text.count("$") + text.count("\\")) / 7,
        })
        patterns = {
            "code": r"\b(def |class |import |function|traceback|repository|bug|implement|compile)",
            "math": r"\b(prove|theorem|triangle|integer|equation|polynomial|calculate)\b|\\boxed",
            "web": r"\b(book|flight|guests|website|click|browser|shopping|hotel)\b",
            "document": r"\b(document|figure|table|chart|page|paper|percentage)\b",
            "multiple_choice": r"(?m)^\s*\(?[A-D][.)]\s",
            "url": r"https?://",
            "image": r"\b(image|picture|diagram|screenshot)\b",
        }
        result.update({f"hint/{key}": float(bool(re.search(pattern, lower, re.I))) for key, pattern in patterns.items()})
    elif group == "item_metadata":
        metadata, interactors = values
        parsed = parse_metadata(metadata)
        # Paper names, competition IDs, problem indices, scores, and arbitrary
        # unknown keys are excluded. Absence means no *recognized* metadata.
        for key in sorted(ITEM_METADATA_KEYS):
            _category(result, f"item/{key}", parsed.get(key, ""))
        tools = parse_metadata(interactors)
        if tools:
            for key in sorted(ITEM_METADATA_KEYS):
                if tools.get(key):
                    _category(result, f"interactor/{key}", tools[key])
        elif interactors and len(interactors) <= 256 and not any(c in interactors for c in "{}[]="):
            _category(result, "interactor_name", interactors)
    else:
        raise ValueError(f"Not a structured group: {group}")
    return result


@dataclass(frozen=True)
class FeatureConfig:
    max_text_chars: int = 8192
    word_features: int = 8000
    char_features: int = 4000
    identity_char_features: int = 1500
    semantic: object = None

    def __post_init__(self) -> None:
        if self.max_text_chars < 32 or min(self.word_features, self.char_features, self.identity_char_features) < 1:
            raise ValueError("Feature limits must be positive; max_text_chars must be >= 32")


@dataclass
class EncodedBlock:
    matrix: sparse.csr_matrix
    row_indices: np.ndarray


class FeatureBlock:
    def __init__(self, group: str, config: FeatureConfig):
        if group not in FEATURE_GROUPS:
            raise ValueError(f"Unknown feature group: {group}")
        self.group, self.config = group, config
        self.encoder = None
        self.identity_encoder = None

    def _text_encoder(self, *, identity: bool = False) -> TfidfVectorizer:
        character = identity or self.group == "item_chars"
        return TfidfVectorizer(
            analyzer="char_wb" if character else "word",
            ngram_range=(3, 5) if character else (1, 2),
            max_features=self.config.identity_char_features if identity else (
                self.config.char_features if character else self.config.word_features),
            sublinear_tf=True, strip_accents="unicode", dtype=np.float64,
        )

    def encode(self, records: Iterable[dict], *, fit: bool = False) -> EncodedBlock:
        fields = GROUP_FIELDS[self.group]
        unique: dict[tuple[str, ...], int] = {}
        indices = []
        for record in records:
            values = tuple(clean(record.get(field)) for field in fields)
            indices.append(unique.setdefault(values, len(unique)))
        values = list(unique)
        if self.group in ("item_words", "item_chars"):
            documents = [bounded_text(value[0], self.config.max_text_chars) for value in values]
            if fit:
                self.encoder = self._text_encoder()
                try:
                    self.encoder.fit(documents)
                except ValueError as error:
                    if "empty vocabulary" not in str(error):
                        raise
                    self.encoder.fit(["emptyvocabularyplaceholder"])
            matrix = self.encoder.transform(documents)
        else:
            features = [structured_features(self.group, value) for value in values]
            if fit:
                self.encoder = DictVectorizer(sparse=True).fit(features)
            matrix = self.encoder.transform(features)
            if self.group == "subject_identity":
                names = []
                for name, _, extra in values:
                    parsed = parse_metadata(extra)
                    names.append(" ".join([name, parsed.get("source_model_name", ""), parsed.get("model_config", "")]))
                if fit:
                    self.identity_encoder = self._text_encoder(identity=True)
                    self.identity_encoder.fit(names if any(name.strip() for name in names) else ["emptyvocabularyplaceholder"])
                matrix = sparse.hstack([matrix, self.identity_encoder.transform(names)], format="csr")
        return EncodedBlock(sparse.csr_matrix(matrix), np.asarray(indices, dtype=np.int64))


class RaschFeatures:
    def __init__(self, groups=FEATURE_GROUPS, config: FeatureConfig = FeatureConfig()):
        self.groups = tuple(groups)
        if len(set(self.groups)) != len(self.groups) or set(self.groups) - set(GROUP_FIELDS):
            raise ValueError("Feature groups must be unique known groups")
        self.config = config
        self.blocks = {}
        for group in self.groups:
            if group == 'item_semantic':
                from .semantic import SemanticBlock
                if config.semantic is None:
                    raise ValueError('Semantic features require a prepared local encoder')
                self.blocks[group] = SemanticBlock(config.semantic)
            else:
                self.blocks[group] = FeatureBlock(group, config)

    def fit_transform(self, records: list[dict]) -> dict[str, EncodedBlock]:
        return {group: block.encode(records, fit=True) for group, block in self.blocks.items()}

    def transform(self, records: list[dict], groups=None) -> dict[str, EncodedBlock]:
        selected = self.groups if groups is None else groups
        return {group: self.blocks[group].encode(records) for group in selected}
