# Feature trust Stage A — controlled results

2026-09-22. Stage A snapshot. The follow-up has subsequently completed:
[Stage B results](feature_refinement_results.md).
[Protocol](feature_trust_plan.md), [architecture](../architecture.md#v3).

## What was tested

Three separately refitted subject functions (none, configuration/time, full)
crossed with five post-fit centered item scales (0, .25, .5, .75, 1).
Representation, L2, group penalty, calibration and offset prior remained fixed
at the V2 final settings. Subject selection used full item strength; item-scale
selection then used the chosen subject function, both on inner held-out domains.

This is a conditional development experiment. The fixed V2 anchor was itself
selected using these public domains. It is not an untouched estimate of the
entire research process.

## Results

Lower is better. Same 140 eligible pairs, three seeds, and six budgets.

| Model/procedure | ALC | Budget 0 | Budget 31 |
|---|---:|---:|---:|
| Full subject, full item effect | 0.186558 | 0.207933 | 0.169557 |
| Config/time, full item effect | 0.186633 | 0.208207 | 0.169553 |
| No subject, full item effect | 0.187902 | 0.211486 | 0.169652 |
| Inner-selected subject | 0.186465 | 0.207669 | 0.169544 |
| Inner-selected subject then item scale | 0.186405 | 0.207217 | 0.169702 |
| Beta control | 0.204758 | 0.267267 | 0.170219 |

Removing every subject feature is not the best fixed arm. The complete selection
procedure improves only about **0.000153 ALC** against its matched full-feature
anchor. Shrinkage improves early-budget aggregate loss while worsening budget 31.
The much larger difference versus the old V2 procedure's 0.194398 is not the
controlled treatment effect: the old procedure selected different settings.

| Outer holdout | Selected subject | Selected item scale |
|---|---|---:|
| Multi-SWE-Bench | None | 0 |
| Real WebAgents | Config/time | 0 |
| ResearchCodeBench | Config/time | .75 |
| SWE-rebench | Full | 0 |
| Final public-data selection (not outer performance) | Config/time | 0 |

Near ties within 0.0001 favor simpler subject functions and smaller item scales.
For ResearchCodeBench's inner selection, the strict best scale was 1; .75 was
within tolerance. For the final-public subject selection, full subjects had the
strict minimum, while config/time was within tolerance. Raw minima and margins
are preserved in
[selected configurations](../../artifacts/results/feature-trust-a/selected_configurations.csv).

## Ranking versus scale

At full item strength, per-domain mean item AUC for the full-subject anchor is
approximately 0.516, 0.511, 0.476, and 0.528 (Multi-SWE-Bench, Real WebAgents,
ResearchCodeBench, SWE-rebench). Shrinking positive scales cannot change those
rankings. The ResearchCodeBench signal is slightly reversed; the other domains'
ranking signal is weak rather than convincingly strong.

At budget 31 the mean gain against the same model flattened across items is
about +0.000223, +0.000143, −0.000115, and +0.000495 respectively. The informative
item effects are already small. A scale-only fix cannot create missing ranking
information, and selecting scale using whole-curve ALC does not guarantee a gain
at the largest label budget.

## Residual evidence for the next experiments

Generated outer diagnostics and four training-side cross-fit sets, each excluding
its named outer benchmark. Descriptors are outcome-blind flags: code, math, web,
document, image, URL, code fences, and text-length thresholds. These overlap and
are not verified task taxonomy.

Residual is outcome minus prediction. For each subject/seed/budget, compare the
mean residual on a tag with its complement. Require at least 15 distinct inputs
on both sides. Average across seeds within subject rather than treating seeds as
additional subjects.

Examples from the training-side diagnostics:

- ResearchCodeBench image-hint contrast: mean about −0.073, SD across subjects
  about 0.069, 31 supported subjects. Negative means the model overpredicts these
  tagged tasks relative to their complement.
- Real WebAgents web-hint contrast: mean about −0.104, subject SD about 0.081,
  23 supported subjects.
- Multi-SWE-Bench code-fence contrast: mean about −0.011 but subject SD about
  0.090 across 81 supported subjects, spanning negative and positive values.

These patterns justify further investigation. They **do not establish a genuine
transferable interaction**: task hints can be misleading, item mixes differ, and
reusing item observations across split seeds does not constitute replication.
Matched-item subject comparisons and a training-only interaction gate are still
required before judging an interaction model.

Metadata coverage matters: task_type and domain are missing for all 73,143
categorical canonical inputs. Language is present for 56,541. Therefore we cannot
quietly treat a nonexistent task_type column as ground-truth taxonomy.

## Verification

- 65 tests pass, including no-outer-label influence on selection, centered scaling,
  zero/full item effects, serialization, and seed-safe residual aggregation.
- All 15 candidates recorded in each of five selection contexts; no invalid candidates.
- All 18 outer arms/procedures have four domains and 420 pair–seed curves.
- Recomputed repeated-response Brier matches within 5.3e-16.
- 96 real-data public prediction API checks match saved predictions exactly.
- Final Stage A export matches its selected candidate and refitted coefficients.
- V2 source modules and saved results were not overwritten.

Evidence: [audit](../../artifacts/results/feature-trust-a/verification.json),
[complete table](../../artifacts/results/feature-trust-a/feature_trust_summary.md),
[residual coverage](../../artifacts/results/feature-trust-a/residuals/coverage.json).

## Next work identified at this snapshot — subsequently completed in Stage B

1. Partition broad feature groups into information-specific groups and refit:
   name memorization versus provider/family versus size/name morphology;
   harness versus reasoning/generation settings; calendar time versus model age;
   item length/format versus task cues; first/mean/last semantic components.
2. Use training-side residual patterns to specify difficulty features with a
   concrete hypothesis, then compare additions/removals in validation. Splitting
   a vector is diagnostic; it does not create new information.
3. Check whether subject-by-task contrasts persist on shared items, and whether
   visible subject features can explain them. Predeclare a support/gain gate
   using only each outer fold's training side.
4. If the gate supports it, fit a small regularized subject-feature × task-feature
   interaction alongside the additive control and select inside validation.

Do not promote this item-blind Stage A artifact as the final solution to the full
objective. The main remaining challenge is useful transferable item information.
