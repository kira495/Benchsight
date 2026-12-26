#!/usr/bin/env python3
"""Audit the competition-relevant Measurement DB tables.

The audit deliberately ignores traces and assets. It validates the joins needed
for predictive modeling and summarizes the subject-benchmark pairs that are
eligible for the competition's test-time-adaptation protocol.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq


RESPONSE_FILENAMES = ("response.parquet", "responses.parquet")
REQUIRED_TABLES = ("benchmarks.parquet", "items.parquet", "subjects.parquet")
ADAPTATION_MIN_ITEMS = 80


@dataclass(frozen=True)
class TableInfo:
    path: Path
    rows: int
    columns: tuple[str, ...]


def parquet_info(path: Path) -> TableInfo:
    metadata = pq.ParquetFile(path).metadata
    return TableInfo(
        path=path,
        rows=metadata.num_rows,
        columns=tuple(metadata.schema.names),
    )


def find_response_table(directory: Path) -> Path:
    matches = [directory / name for name in RESPONSE_FILENAMES if (directory / name).is_file()]
    if len(matches) != 1:
        names = ", ".join(path.name for path in matches) or "none"
        raise ValueError(f"{directory}: expected exactly one response table; found {names}")
    return matches[0]


def discover_benchmarks(data_root: Path) -> list[Path]:
    directories = []
    for directory in sorted(path for path in data_root.iterdir() if path.is_dir()):
        if all((directory / name).is_file() for name in REQUIRED_TABLES):
            find_response_table(directory)
            directories.append(directory)
    if not directories:
        raise ValueError(f"No benchmark table directories found beneath {data_root}")
    return directories


def read_columns(path: Path, requested: list[str]) -> pd.DataFrame:
    available = set(parquet_info(path).columns)
    columns = [column for column in requested if column in available]
    return pd.read_parquet(path, columns=columns)


def missing_count(frame: pd.DataFrame, column: str) -> int | None:
    if column not in frame:
        return None
    series = frame[column]
    blank = series.astype("string").str.strip().eq("").fillna(False)
    return int((series.isna() | blank).sum())


def audit_benchmark(directory: Path) -> tuple[dict[str, Any], pd.DataFrame]:
    benchmark_path = directory / "benchmarks.parquet"
    items_path = directory / "items.parquet"
    subjects_path = directory / "subjects.parquet"
    responses_path = find_response_table(directory)

    infos = {
        "benchmarks": parquet_info(benchmark_path),
        "items": parquet_info(items_path),
        "subjects": parquet_info(subjects_path),
        "responses": parquet_info(responses_path),
    }

    benchmarks = read_columns(
        benchmark_path,
        [
            "benchmark_id",
            "name",
            "version",
            "response_type",
            "response_scale",
            "categorical",
        ],
    )
    items = read_columns(
        items_path,
        ["item_id", "benchmark_id", "content", "item_features", "asset_manifest"],
    )
    subjects = read_columns(
        subjects_path,
        [
            "subject_id",
            "normalized_name",
            "provider",
            "release_date",
            "access_date",
            "harness",
            "harness_version",
            "reasoning_effort",
            "subject_features_extra",
        ],
    )
    responses = read_columns(
        responses_path,
        ["response_id", "subject_id", "item_id", "benchmark_id", "trial", "response"],
    )

    required_response_columns = {"subject_id", "item_id", "benchmark_id", "response"}
    missing_response_columns = sorted(required_response_columns - set(responses.columns))
    if missing_response_columns:
        raise ValueError(
            f"{responses_path}: missing required columns {', '.join(missing_response_columns)}"
        )

    numeric_response = pd.to_numeric(responses["response"], errors="coerce")
    valid_binary = numeric_response.isin([0.0, 1.0])
    missing_response = numeric_response.isna()
    nonbinary_response = numeric_response.notna() & ~valid_binary
    out_of_range_response = numeric_response.notna() & ~numeric_response.between(0.0, 1.0)

    benchmark_row = benchmarks.iloc[0] if not benchmarks.empty else pd.Series(dtype="object")
    categorical_value = benchmark_row.get("categorical")
    categorical = None if pd.isna(categorical_value) else bool(categorical_value)

    known_items = set(items.get("item_id", pd.Series(dtype="object")).dropna())
    known_subjects = set(subjects.get("subject_id", pd.Series(dtype="object")).dropna())
    unknown_item_rows = int((~responses["item_id"].isin(known_items)).sum())
    unknown_subject_rows = int((~responses["subject_id"].isin(known_subjects)).sum())

    item_benchmarks = items[["item_id", "benchmark_id"]].drop_duplicates("item_id")
    joined = responses.merge(
        item_benchmarks,
        on="item_id",
        how="left",
        suffixes=("_response", "_item"),
    )
    benchmark_mismatch_rows = int(
        (
            joined["benchmark_id_item"].notna()
            & joined["benchmark_id_response"].ne(joined["benchmark_id_item"])
        ).sum()
    )

    pair_stats = (
        responses.assign(response_numeric=numeric_response)
        .groupby(["subject_id", "benchmark_id"], dropna=False)
        .agg(
            response_rows=("item_id", "size"),
            distinct_items=("item_id", "nunique"),
            mean_response=("response_numeric", "mean"),
        )
        .reset_index()
    )
    pair_stats["repeated_response_rows"] = (
        pair_stats["response_rows"] - pair_stats["distinct_items"]
    )
    pair_stats["adaptation_eligible"] = pair_stats["distinct_items"] >= ADAPTATION_MIN_ITEMS
    pair_stats.insert(0, "collection", directory.name)

    summary: dict[str, Any] = {
        "collection": directory.name,
        "files": {key: str(info.path) for key, info in infos.items()},
        "table_rows": {key: info.rows for key, info in infos.items()},
        "table_columns": {key: list(info.columns) for key, info in infos.items()},
        "benchmark_ids": int(benchmarks.get("benchmark_id", pd.Series(dtype="object")).nunique()),
        "response_type": benchmark_row.get("response_type"),
        "response_scale": benchmark_row.get("response_scale"),
        "categorical": categorical,
        "distinct_items": int(items.get("item_id", pd.Series(dtype="object")).nunique()),
        "distinct_subjects": int(subjects.get("subject_id", pd.Series(dtype="object")).nunique()),
        "distinct_response_items": int(responses["item_id"].nunique()),
        "distinct_response_subjects": int(responses["subject_id"].nunique()),
        "subject_benchmark_pairs": int(len(pair_stats)),
        "adaptation_eligible_pairs": int(pair_stats["adaptation_eligible"].sum()),
        "binary_response_rows": int(valid_binary.sum()),
        "nonbinary_response_rows": int(nonbinary_response.sum()),
        "missing_response_rows": int(missing_response.sum()),
        "out_of_range_response_rows": int(out_of_range_response.sum()),
        "mean_response": float(numeric_response.mean()) if numeric_response.notna().any() else None,
        "repeated_response_rows": int(len(responses) - responses[["subject_id", "item_id"]].drop_duplicates().shape[0]),
        "duplicate_response_ids": (
            int(responses["response_id"].duplicated().sum()) if "response_id" in responses else None
        ),
        "unknown_item_rows": unknown_item_rows,
        "unknown_subject_rows": unknown_subject_rows,
        "benchmark_mismatch_rows": benchmark_mismatch_rows,
        "missing": {
            "item_content": missing_count(items, "content"),
            "item_features": missing_count(items, "item_features"),
            "normalized_name": missing_count(subjects, "normalized_name"),
            "provider": missing_count(subjects, "provider"),
            "harness": missing_count(subjects, "harness"),
            "reasoning_effort": missing_count(subjects, "reasoning_effort"),
        },
    }
    return summary, pair_stats


def audit_dataset(data_root: Path) -> tuple[dict[str, Any], pd.DataFrame]:
    summaries = []
    pair_frames = []
    for directory in discover_benchmarks(data_root):
        summary, pairs = audit_benchmark(directory)
        summaries.append(summary)
        pair_frames.append(pairs)

    all_pairs = pd.concat(pair_frames, ignore_index=True)
    result = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "data_root": str(data_root.resolve()),
        "adaptation_min_items": ADAPTATION_MIN_ITEMS,
        "collections": summaries,
        "totals": {
            "collections": len(summaries),
            "items": sum(item["distinct_items"] for item in summaries),
            "subjects_within_collections": sum(item["distinct_subjects"] for item in summaries),
            "response_rows": sum(item["table_rows"]["responses"] for item in summaries),
            "subject_benchmark_pairs": int(len(all_pairs)),
            "adaptation_eligible_pairs": int(all_pairs["adaptation_eligible"].sum()),
            "categorical_response_rows": sum(
                item["table_rows"]["responses"]
                for item in summaries
                if item["categorical"] is True
            ),
            "categorical_adaptation_eligible_pairs": sum(
                item["adaptation_eligible_pairs"]
                for item in summaries
                if item["categorical"] is True
            ),
            "nonbinary_response_rows": sum(item["nonbinary_response_rows"] for item in summaries),
            "missing_response_rows": sum(item["missing_response_rows"] for item in summaries),
            "out_of_range_response_rows": sum(
                item["out_of_range_response_rows"] for item in summaries
            ),
            "unknown_item_rows": sum(item["unknown_item_rows"] for item in summaries),
            "unknown_subject_rows": sum(item["unknown_subject_rows"] for item in summaries),
            "benchmark_mismatch_rows": sum(item["benchmark_mismatch_rows"] for item in summaries),
        },
    }
    return result, all_pairs


def format_optional(value: Any) -> str:
    return "n/a" if value is None else str(value)


def render_markdown(audit: dict[str, Any], pairs: pd.DataFrame) -> str:
    totals = audit["totals"]
    lines = [
        "# Measurement DB audit",
        "",
        f"Generated: `{audit['generated_at']}`",
        f"Data root: `{audit['data_root']}`",
        "",
        "This report reads benchmark, item, subject, and response tables only. "
        "Trace and asset payloads are intentionally excluded.",
        "",
        "## Overall",
        "",
        "| Collections | Items | Response rows | Subject–benchmark pairs | Eligible pairs (≥80 items) |",
        "|---:|---:|---:|---:|---:|",
        (
            f"| {totals['collections']:,} | {totals['items']:,} | "
            f"{totals['response_rows']:,} | {totals['subject_benchmark_pairs']:,} | "
            f"{totals['adaptation_eligible_pairs']:,} |"
        ),
        "",
        "## Collections",
        "",
        "| Collection | Response type | Categorical | Items | Subjects | Responses | Pairs | Eligible | Mean | Repeated |",
        "|---|---|:---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in audit["collections"]:
        mean = item["mean_response"]
        mean_text = "n/a" if mean is None else f"{mean:.4f}"
        lines.append(
            f"| {item['collection']} | {format_optional(item['response_type'])} | "
            f"{format_optional(item['categorical'])} | {item['distinct_items']:,} | "
            f"{item['distinct_subjects']:,} | {item['table_rows']['responses']:,} | "
            f"{item['subject_benchmark_pairs']:,} | {item['adaptation_eligible_pairs']:,} | "
            f"{mean_text} | {item['repeated_response_rows']:,} |"
        )

    lines.extend(
        [
            "",
            "## Response scales",
            "",
            "Fractional responses are expected for non-categorical and mixed-scale collections; "
            "they are not automatically data errors. The initial competition baseline should be "
            "evaluated separately on strictly categorical collections before deciding how to use "
            "continuous public responses.",
            "",
            "| Collection | Scale | Binary rows | Fractional rows | Missing rows |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for item in audit["collections"]:
        lines.append(
            f"| {item['collection']} | {format_optional(item['response_scale'])} | "
            f"{item['binary_response_rows']:,} | {item['nonbinary_response_rows']:,} | "
            f"{item['missing_response_rows']:,} |"
        )

    lines.extend(
        [
            "",
            "## Integrity checks",
            "",
            "| Check | Count |",
            "|---|---:|",
            f"| Missing response values | {totals['missing_response_rows']:,} |",
            f"| Response values outside [0, 1] | {totals['out_of_range_response_rows']:,} |",
            f"| Response rows with unknown items | {totals['unknown_item_rows']:,} |",
            f"| Response rows with unknown subjects | {totals['unknown_subject_rows']:,} |",
            f"| Response/item benchmark mismatches | {totals['benchmark_mismatch_rows']:,} |",
            "",
            "## Missing competition-facing attributes",
            "",
            "| Collection | Item content | Item features | Model name | Provider | Harness | Reasoning effort |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for item in audit["collections"]:
        missing = item["missing"]
        lines.append(
            f"| {item['collection']} | {format_optional(missing['item_content'])} | "
            f"{format_optional(missing['item_features'])} | "
            f"{format_optional(missing['normalized_name'])} | "
            f"{format_optional(missing['provider'])} | {format_optional(missing['harness'])} | "
            f"{format_optional(missing['reasoning_effort'])} |"
        )

    eligible = pairs[pairs["adaptation_eligible"]].sort_values(
        ["collection", "distinct_items", "subject_id"], ascending=[True, False, True]
    )
    lines.extend(
        [
            "",
            "## Adaptation-eligible pairs",
            "",
            "Pairs require at least 80 distinct items. IDs below are public-training identifiers, "
            "not hidden competition aliases.",
            "",
            "| Collection | Subject ID | Benchmark ID | Distinct items | Responses | Mean response |",
            "|---|---|---|---:|---:|---:|",
        ]
    )
    if eligible.empty:
        lines.append("| _none_ | | | | | |")
    else:
        for row in eligible.itertuples(index=False):
            lines.append(
                f"| {row.collection} | `{row.subject_id}` | `{row.benchmark_id}` | "
                f"{row.distinct_items:,} | {row.response_rows:,} | {row.mean_response:.4f} |"
            )
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data/measurement-db"))
    parser.add_argument(
        "--output", type=Path, default=Path("docs/reports/measurement_db_audit.md")
    )
    parser.add_argument(
        "--json", type=Path, default=Path("docs/reports/measurement_db_audit.json")
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    audit, pairs = audit_dataset(args.data_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render_markdown(audit, pairs), encoding="utf-8")
    args.json.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {args.output} and {args.json}")


if __name__ == "__main__":
    main()
