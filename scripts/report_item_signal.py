#!/usr/bin/env python3
"""Build descriptive evidence tables without selecting from outer outcomes."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def table(frame, digits=6):
    def cell(value):
        if isinstance(value, (float, np.floating)):
            return "undefined" if not np.isfinite(value) else f"{value:.{digits}f}"
        return str(value)
    return "\n".join(["| " + " | ".join(map(str, frame.columns)) + " |",
                      "|" + "---|"*len(frame.columns),
                      *("| " + " | ".join(cell(v) for v in row) + " |" for row in frame.itertuples(index=False, name=None))])


def aggregate_static(frame, keys):
    columns = ["brier", "item_gain", "auc", "prediction_variance", "soft_ce", "repeat_variance"]
    # Fold repetitions are not additional independent subjects/domains.
    pairs = frame.groupby([*keys, "benchmark_id", "subject_id"])[columns].mean().reset_index()
    rows = []
    for identity, group in pairs.groupby(keys):
        identity = identity if isinstance(identity, tuple) else (identity,)
        row = dict(zip(keys, identity))
        row.update(pairs=len(group), domains=group.benchmark_id.nunique(), auc_pairs=int(group.auc.notna().sum()))
        row.update(group[columns].mean().to_dict())
        row["domain_equal_brier"] = group.groupby("benchmark_id").brier.mean().mean()
        row["domain_equal_item_gain"] = group.groupby("benchmark_id").item_gain.mean().mean()
        rows.append(row)
    return pd.DataFrame(rows)


def report(output):
    manifest = json.loads((output / "manifest.json").read_text())
    static = pd.read_parquet(output / "static_metrics.parquet")
    matched = pd.read_parquet(output / "matched_items.parquet")
    pairs = pd.read_parquet(output / "outer_pairs.parquet")
    budgets = pd.read_parquet(output / "outer_budgets.parquet")
    assignments = pd.read_parquet(output / "assignments.parquet")
    # Do not issue a complete-looking report over a partial sweep.
    expected_arms = {f"item_l2_{p:g}" for p in manifest["config"]["item_penalties"]} | {"subject_only"}
    domains = sorted(assignments.benchmark_id.unique())
    assert set(static.arm) == expected_arms
    for regime, count in (("within", manifest["config"]["folds"]), ("outer", len(domains))):
        for arm in expected_arms:
            assert static[(static.regime == regime) & (static.arm == arm)].fold.nunique() == count
    summary = aggregate_static(static, ["regime", "partition", "variant", "arm"])
    summary.to_csv(output / "diagnostic_coverage_summary.csv", index=False)
    columns = ["regime", "partition", "arm", "pairs", "auc_pairs", "brier", "item_gain", "auc", "prediction_variance"]
    lines = ["# Item signal and independent regularization: evidence tables", "",
             "All figures are development evidence on four previously examined public domains. "
             "Lower Brier/ALC is better; positive item gain is better. AUC is within-pair and binary-only. "
             "Training means resubstitution, not a generalization estimate.", "",
             "## Training and held-out diagnostics", "",
             table(summary[summary.variant.eq("full")][columns]), "",
             "Brier is response-weighted within pairs and pair-equal across pairs. Fold repetitions are averaged "
             "within each pair first. Undefined AUC pairs are excluded only from AUC. "
             "Item gain compares each prediction with a constant at its own evaluation mean prediction; "
             "it isolates variation but is not the refitted control.", "",
             "## Identical held-out items: familiar versus unseen domains", ""]
    matched_summary = aggregate_static(matched, ["regime", "arm"])
    matched_summary.to_csv(output / "matched_coverage_summary.csv", index=False)
    lines += [table(matched_summary[["regime", "arm", "pairs", "auc_pairs", "brier", "item_gain", "auc",
                                     "domain_equal_brier", "domain_equal_item_gain"]]), "",
              "These rows use identical query items. Familiar-domain models have seen other items from the "
              "query domain and often the same subjects; unseen-domain models have not. Training set sizes "
              "also differ, so the gap is descriptive, not an isolated causal effect of domain shift.", ""]
    eligible = assignments.groupby(["benchmark_id", "subject_id"]).item_id.nunique()
    eligible = eligible[eligible >= manifest["config"]["min_items"]].index
    mask = pd.MultiIndex.from_frame(matched[["benchmark_id", "subject_id"]]).isin(eligible)
    sensitivity = aggregate_static(matched[mask], ["regime", "arm"])
    sensitivity.to_csv(output / "matched_eligible_pairs.csv", index=False)
    lines += ["### Sensitivity: only acquisition-eligible pairs", "",
              "Eligibility is based on the full pair's item count, not its smaller held-out fold. "
              "The predictions are still static held-out-item diagnostics, not acquisition scores.", "",
              table(sensitivity[["regime", "arm", "pairs", "auc_pairs", "brier", "item_gain", "auc"]]), ""]
    primary = []
    for (arm, variant), group in pairs.groupby(["arm", "variant"]):
        bs = budgets[(budgets.arm == arm) & (budgets.variant == variant)]
        primary.append({"arm": arm, "variant": variant, "curves": len(group), "domains": group.benchmark_id.nunique(),
                        "ALC": group.alc.mean(), "B0": bs[bs.budget.eq(0)].brier.mean(),
                        "B31": bs[bs.budget.eq(31)].brier.mean(),
                        "domain_equal_ALC": group.groupby("benchmark_id").alc.mean().mean()})
    primary = pd.DataFrame(primary)
    primary.to_csv(output / "outer_summary.csv", index=False)
    lines += ["## Competition-style outer acquisition", "", table(primary), "",
              "Fixed arms describe the sweep; only nested_selected selects a penalty without its outer outcomes. "
              "Centered-flat removes the item effect after fitting using the training mean; subject_only refits "
              "without item groups. Neither control learns from held-out labels except through the declared online offset.", ""]
    per_domain = pairs[pairs.variant.eq("full")].groupby(["benchmark_id", "arm"]).alc.mean().unstack("arm")
    per_domain.to_csv(output / "outer_alc_by_domain.csv")
    lines += ["### Per-domain ALC", "", table(per_domain.reset_index()), ""]
    choices = []
    for domain in domains:
        result = json.loads((output / "selections" / f"{domain}.json").read_text())
        for candidate in result["scores"]:
            choices.append({"outer": domain, "item_penalty": candidate["item_penalty"], "inner_ALC": candidate["alc"],
                            "selected": candidate == result["selected"], "inner_curves": candidate["curves"]})
    choices = pd.DataFrame(choices)
    choices.to_csv(output / "selection_scores.csv", index=False)
    lines += ["## Inner selection curves", "", table(choices), "",
              "The 0.0001 near-tie rule favors stronger regularization and is not a confidence interval. "
              "A selected or best-scoring boundary does not establish a global optimum.", ""]
    matched_domain = matched.groupby(["regime", "arm", "benchmark_id", "subject_id"])[["item_gain", "auc", "brier"]].mean()
    matched_domain = matched_domain.groupby(["regime", "arm", "benchmark_id"]).mean().reset_index()
    lines += ["## Matched diagnostics by domain", "", table(matched_domain), ""]
    coverage = assignments.groupby(["benchmark_id", "fold"]).agg(inputs=("input_id", "size"),
                subjects=("subject_id", "nunique"), source_items=("item_id", "nunique"), groups=("item_group", "nunique")).reset_index()
    coverage.to_csv(output / "split_coverage.csv", index=False)
    lines += ["## Grouped-fold coverage", "", table(coverage), ""]
    fits = [json.loads(path.read_text()) for path in (output / "fits").glob("*/*.json")]
    lines += [f"{len(fits)} unique fitted models. All converged: {all(f['fit']['converged'] for f in fits)}. "
              f"Iterations range {min(f['fit']['iterations'] for f in fits)}–{max(f['fit']['iterations'] for f in fits)}. "
              f"Maximum reported absolute optimizer gradient: {max(f['fit']['gradient_max_abs'] for f in fits):.3g}.", ""]
    verification = output / "verification.json"
    if verification.exists():
        verified = json.loads(verification.read_text())
        lines += ["## Independent audit", "", f"Complete: {verified['complete']}; "
                  f"{verified['evaluations']} evaluations, {verified['score_checks']} reconstructed score checks, "
                  f"{verified['public_api_comparisons']} public-API comparisons. "
                  f"Maximum Brier reconstruction error {verified['max_brier_error']:.3g}; "
                  f"maximum public-API error {verified['max_runtime_error']:.3g}.", ""]
    else:
        lines += ["Independent audit is pending; these tables are not completion evidence by themselves.", ""]
    (output / "evidence_summary.md").write_text("\n".join(lines))
    print(primary.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts/results/item-signal-c")
    report(parser.parse_args().output_dir)
