# Feature study completed: finer groups, difficulty additions, interaction gate

2026-09-22. [Declared Stage B protocol](feature_refinement_plan.md),
[Stage A results](feature_trust_stage_a.md), [architecture](../architecture.md#v4).

## Bottom line

We completed the controlled subject/item-trust study and the finer feature study.
The finer groups are informative, but the larger selection procedure did **not**
beat Stage A. Keep Stage A and the item-blind control as comparison baselines;
do not promote Stage B merely because it is more elaborate.

| Procedure | ALC | Budget 31 |
|---|---:|---:|
| Fixed full-feature anchor | 0.186558 | 0.169557 |
| Stage A: select subject function | 0.186465 | 0.169544 |
| Stage A: select subject, then item trust | 0.186405 | 0.169702 |
| Stage B: finer additive selection | 0.186518 | 0.169734 |
| Stage B: gated procedure | 0.186518 | 0.169734 |

Lower is better. Stage B improves only 0.000040 over its matched full anchor
and is **0.000113 worse than Stage A**. None of these tiny differences establishes
a broad generalization gain. Four previously examined domains remain the
fundamental evidence limitation.

The full-partition anchor reproduces Stage A's original anchor almost exactly:
maximum pair–seed ALC difference 1.03e-12. Thus the finer grouping itself did not
quietly change the model, objective, or scale.

## What the refitted finer groups tell us

These are matched, independently refitted fixed-arm comparisons, not coefficient
magnitude rankings. A negative delta means the removal/addition improved ALC.

| Change versus full anchor | ALC delta | Interpretation under this setup |
|---|---:|---|
| Remove all subject features | +0.001344 | Subject information still helps overall |
| Remove calendar dates | +0.000284 | A useful predictive proxy; not proof dates causally measure ability |
| Remove model age | +0.000254 | Also useful; worse in all four domains, though one change is negligible |
| Remove provider/family | +0.000055 | Small aggregate contribution, domain-dependent |
| Remove exact names/aliases | +0.000003 | Little unique incremental signal here |
| Remove reasoning settings | Approximately zero | Sparse/missing/constant information limits the test |
| Remove sampling settings | Approximately zero | Same limitation |
| Remove broad item task cues | −0.000275 | The broad keyword flags are often harmful; three domains improve |
| Remove item length | −0.000015 | Mixed: hurts Multi-SWE-Bench, helps the other three |
| Remove first/mean/last semantic component | About −0.000002 / +0.000004 / +0.000004 | Very small marginal effects; correlated components and strong regularization matter |
| Add visual-requirement features | −0.000049 | Small, mixed two-domain gain |
| Add action/constraint counts | +0.000082 | Hurts three domains; more counts are not automatically better difficulty features |
| Add language metadata | −0.000159 | Small gain in three domains; do not confuse context/prior information with item ranking |
| Add all three new groups | −0.000128 | Small gain in all four fixed-arm comparisons, not the selected winner |

The semantic removal results do not prove semantic text is useless in every
model. They measure incremental contribution under this fixed representation,
strong L2, and correlated first/mean/last components. Similarly, missing
configuration features cannot be declared intrinsically uninformative.

Language coverage is highly collection-dependent. A language/missingness feature
can shift a benchmark's prior or redistribute other fitted effects; its aggregate
gain is not evidence that it learned transferable within-benchmark difficulty.
The new visual/action features remain proxies for requirements, not access to
the actual images, browser state, hidden tests, or repository execution.

Fixed-arm outer results diagnose strengths and weaknesses. We did not use their
outer ranking to choose the saved artifact after the fact.

Full tables: [matched group effects](../../artifacts/results/feature-refinement-b/feature_group_effects.csv),
[per-domain effects](../../artifacts/results/feature-refinement-b/feature_group_effects_by_benchmark.csv),
[ranking and item gain](../../artifacts/results/feature-refinement-b/ranking_and_item_gain.csv).

## What happened to the interaction hypothesis?

Stage A found subject-by-task residual variation, but different subjects could
have faced different items. Stage B matched subjects on identical visible item
fields and checked whether their task-relative residual differences replicated
across deterministic, separate item halves.

The strongest per-domain replication fractions were approximately:

- Real WebAgents: 0.322 for web hints, 323 eligible subject pairs.
- ResearchCodeBench: 0.314 for image hints, 465 eligible subject pairs.
- Multi-SWE-Bench: 0.288 for math hints, 601 eligible subject pairs.
- SWE-rebench: no subject-pair test is possible with one subject.

None reached the declared 0.65 threshold, with required item/pair/subject support.
All five selection-context gates were closed, including the final-public context.
Therefore **no real-data interaction fit was run or selected**.

The 63-coefficient interaction implementation is tested: it can change item
rankings by subject, uses training-only feature scaling, and works through the
public prediction/serialization path. Synthetic end-to-end tests cover an open
gate and all three interaction penalties. This is engineering coverage, **not**
evidence that it helps on Measurement DB.

The gate is deliberately conservative and can miss localized effects. Subject
pairs overlap; this is not a significance test. A closed gate does not establish
that all interactions are absent or useless. It means the predeclared criterion
did not justify moving this run beyond the additive model.

[Shared-item gate table](../../artifacts/results/feature-refinement-b/shared_item_gate_summary.csv),
[trial records](../../artifacts/results/feature-refinement-b/matched_interaction_trials.csv).

## Selection and artifact

Outer selections:

| Outer holdout | Refitted removal | Item scale |
|---|---|---:|
| Multi-SWE-Bench | Subject calendar | 0 |
| Real WebAgents | Item task cues | 1 |
| ResearchCodeBench | Item task cues | 1 |
| SWE-rebench | Item task cues | 0 |

The all-public fit removes item cues, retains the full subject function, and
selects item scale zero. Its **inner selection ALC is 0.186298, not its outer
performance**. The strict minimum was 0.186267; the declared .0001 simplicity
tie rule selected the simpler option. No new requirement group or interaction
is in this artifact.

Even with zero item scale at inference, a refitted item-group removal can change
predictions: training jointly allocates effects among intercept, subject ability,
and difficulty before centering/shrinkage.

The artifact is [final_model.joblib](../../artifacts/results/feature-refinement-b/final_model.joblib),
with [manifest](../../artifacts/results/feature-refinement-b/final_model_manifest.json).
It is a separately preserved research export, not a replacement competition
submission or a claim to outperform Stage A. It still depends on local encoder
assets when item features are evaluated.

## Verification and completion evidence

- 74 tests pass, including exact feature partition, fit equivalence, label/ID
  isolation, shared-item matching, open/closed gate behavior, serialization,
  and rejection of incomplete selection evidence.
- Stage A was re-audited against unchanged original source/data hashes: all
  three subject functions, all five item scales, all five selection contexts,
  all four domains, and 96 real public-API comparisons.
- Stage B recorded 330 candidate scores (66 × five selection contexts), with
  no invalid candidate. There were 221 fitted models and 11 training feature caches.
- All 88 outer fixed feature-removal/addition/control fits were checked, as
  were all 24 outer procedures/arms with 420 pair–seed curves each.
- Shared-item contrasts and all five gate decisions were recomputed from data.
- Repeated-response Brier reconstructs within 6.7e-16; 96 Stage B public-API
  predictions match saved values exactly.
- Final export hash, selected configuration, groups, coefficients, and centered
  item scaling match the separately fitted all-public candidate.
- Stage A/V2 model artifacts and their original source files were preserved.

[Stage A audit](../../artifacts/results/feature-trust-a/verification.json),
[Stage B audit](../../artifacts/results/feature-refinement-b/verification.json).

## Decision

The requested experiment sequence is complete, including the conditional
interaction decision. It did not establish a winning item-aware model.
Keep the controlled baselines and use these results to avoid treating every
metadata field, keyword, or embedding component as equally useful.

Future research, outside this completed sequence, should target new observable
task requirements/execution context or better validated difficulty supervision.
A broader interaction study would need a separately declared, more sensitive
diagnostic and fresh evaluation; we should not relax this run's gate after seeing
its result or jump straight to large multidimensional capacity.
