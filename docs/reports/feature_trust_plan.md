# Feature trust and residual study — predeclared protocol

2026-09-22. Stage A was declared before its run and is now complete and audited.
See [Stage A findings](feature_trust_stage_a.md). Stage B is also complete:
[declared protocol](feature_refinement_plan.md), [results](feature_refinement_results.md).
This follows the completed V2 study, not a fresh untouched benchmark test.

## Full research objective

1. Compare no subject features, configuration/time only, and full subject features.
2. Test zero, partial, and full item trust using inner validation.
3. Diagnose finer subject/item feature strengths and weaknesses with refitted
   ablations; propose difficulty-specific features from residual evidence.
4. Check subject-by-task residual structure; test a small interaction only when
   supported by a training-side diagnostic, with validation for selection.

Completion of the first controlled comparison does not complete this objective.

## Stage A: controlled subject and item trust

Use the V2 final configuration as a fixed development anchor: categorical training,
semantic + structural items, no item metadata, L2 0.1, identity penalty 10,
identity calibration, MAP offset prior SD 1. Subject variants are:

- none: no subject feature groups, f(s)=0;
- config_time: configuration and time only;
- full: identity, configuration, time.

Refit each subject variant on identical permitted training data. Hold the
feature representation and all other settings fixed. Refitting may change fitted
item coefficients; freezing them from the full-subject fit would be a different
question and is not the primary comparison.

For each fitted backbone compute its training-pair-weighted mean difficulty m.
Write g(i)=b(i)-m and c*=c-m, then predict

    p = sigmoid(c* + f(s) - kappa*g(i) + delta).

Thus kappa=1 exactly recovers the fitted model; kappa=0 is item-blind while
retaining the training-reference level. This avoids a confound from the arbitrary
location of Rasch difficulty. Scale coefficients after fitting, not during fitting:
otherwise refitting could absorb kappa into g and change effective regularization.
Recompute the MAP offset from correspondingly scaled acquired-input logits.

Predeclared kappa grid: 0, 0.25, 0.5, 0.75, 1.
Generate the complete 3-by-5 matched grid.

For each outer held-out categorical benchmark:

1. On the remaining categorical domains, do inner leave-one-benchmark-out scoring.
2. Select the subject function using kappa=1 only.
3. For that subject function select kappa using the same inner folds.
4. Persist all scores and both selections before outer scoring.
5. Evaluate all fixed arms, the selected subject procedure, selected shrinkage
   procedure, and Beta control on the outer domain.

Use the existing 80-item eligibility, seeds 0/1/2, nested random acquisition
prefixes, budgets 0/1/3/7/15/31, pair-equal Brier ALC and repeated-response
variance handling. Ties within 0.0001 prefer fewer subject groups, then smaller
kappa. Numerical failures must be recorded and excluded, never silently replaced.
Final all-public selection/refit is separate from outer performance.

Record per-domain, per-budget, and fixed-arm matched results, including item AUC
and the flat-prediction diagnostic. Positive kappa leaves ranking unchanged;
changes in loss measure trust/scale, whereas AUC diagnoses ranking. Kappa=0
being selected alone does not establish whether ranking is reversed, noise, or
too weak to justify any tested positive scale.
Report strict minima and selection margins as well: the predeclared near-tie
rule can select zero without zero having the numerically lowest loss.

All-public V2 choices have already seen these domains. Outer labels are excluded
from this procedure's fitting and selection, but results are conditional
development evidence for this fixed anchor, not a pristine nested estimate of
the entire research history.

## Stage B: residual-led refinement (original scope; subsequently completed)

Inspect item-level and subject-by-task residuals on permitted training-side
cross-fits. Use only available metadata or outcome-blind task descriptors for
task types. Separate pair-level calibration error from within-pair patterns.
Require support counts, avoid treating seeds/repeated responses as independent
subjects, and distinguish missing categories from observed values.

Use the findings to predeclare a bounded set of finer feature removals/additions
and an interaction diagnostic gate before the next selection run. Refitted
feature ablations, not coefficient magnitude, determine utility. Finer groups
must represent distinct information; merely renaming existing columns creates
no new signal.

An interaction trial must exclude its outer domain from the diagnostic/gate,
fit, and selection. Report skipped gates as well as successful trials. Compare
against the controlled additive model before considering large multidimensional
models. Update this protocol with the exact Stage B candidates and gate before
running them; preserve the Stage A declaration and results.
