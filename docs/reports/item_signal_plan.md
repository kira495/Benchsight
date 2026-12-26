# Item signal and independent regularization diagnostic

Declared 2026-09-23, before inspecting this experiment's real-data results.

## Questions and fixed choices

1. Does item prediction fail on training data, new items in familiar domains,
   or only in new domains?
2. Is the item head suppressed by the subject head's regularization setting?

Keep the Stage A full-feature anchor: categorical collections with native
outcomes, subject identity/config/time, item structure and frozen E5 semantic
features, identity calibration, MAP online offset with prior SD 1. No feature
selection, new embeddings, interaction, 2PL, or nonlinear head in this study.
Keep item trust at one. This is a diagnostic, not a new submission export.

The existing group-penalty API implements

\[
L=\sum_q\omega_q[\log(1+e^{z_q})-\bar y_qz_q]
 +\tfrac12\lambda_s(10\|u_{identity}\|^2+
 \|u_{config}\|^2+\|u_{time}\|^2)
 +\tfrac12\lambda_i(\|v_{structure}\|^2+\|v_{semantic}\|^2).
\]

Fix lambda_s = 0.1; sweep lambda_i = 0.0001, 0.001, 0.01, 0.1, 1.
The 0.1 arm reproduces the earlier anchor. Independently refit a subject-only
control for each training split. Also score each item model after training-only
mean-centered removal of its item effect. This separates learned item variation
from changes in fitted subject/intercept effects. No coefficient-magnitude ranking.

## Splits and selection

- Form connected item groups using collection/item ID and exact nonempty stripped
  full text. All subjects, variants/interactors, and repeats stay together. Text
  duplicates under different IDs are grouped conservatively; near-duplicates are
  not detected. Grouping uses no outcomes or subject metadata.
- Five deterministic content-group folds over all categorical domains. Each fit
  uses four folds; evaluate both its training inputs (resubstitution) and its
  held-out fold (familiar-domain unseen items). Subjects may be familiar: this
  diagnostic is not an unknown-subject or competition performance estimate.
- Four whole-domain holdouts; purge overlapping item groups from training.
  Score every fixed penalty, but do not choose a penalty from outer outcomes.
- For each outer domain, choose lambda_i by pair-equal acquisition ALC on the
  three remaining inner held-out domains. Inner training excludes both outer
  and inner domains and their item groups. Within 0.0001 ALC of the minimum,
  prefer the stronger item penalty. Save selection before outer evaluation.
  This is a pragmatic simplicity tolerance, not a significance threshold.
- Compare familiar-domain and unseen-domain predictions on the **same held-out
  items**, using fixed-penalty models, to reduce item-mix confounding. Their
  training populations and sizes still differ; this is not a causal domain-shift
  decomposition.

## Evidence and interpretation

Static diagnostics: per-pair Brier, native soft cross-entropy, empirical repeat
variance, within-pair AUC only for genuinely binary responses, item variation,
covariance, and Brier gain over same-mean flat predictions. Keep fractional
targets fractional. Include actual refitted subject-only and centered-flat
controls. Pair-equal and domain-equal summaries must include coverage.

Outer/inner acquisition: unchanged 80-item eligibility, seeds 0/1/2, budgets
0/1/3/7/15/31, original repeated-response Brier/ALC. Familiar-domain diagnostics
use all held-out items and do not pretend smaller pools reproduce this protocol.
Regularization curves compare training/validation; no sample-size learning curve
is implied. Raw training and test Brier can differ because outcome mix differs;
interpret item gains/rankings and matched comparisons together.

Weak training fit despite relaxed penalties suggests inadequate information or
mapping, but does not establish an irreducible noise floor. Strong training and
weak familiar-domain validation suggests overfitting. Strong familiar-domain
ranking and weak unseen-domain ranking suggests transfer failure. Multiple
patterns may coexist. Investigate optimizer convergence before interpreting fit.

No automatic search expansion or architecture change. Boundary optima are
reported as unresolved, not called optimal. Preserve old model files and record
source/data/configuration hashes, splits, predictions, fit convergence, tests,
runtime/API checks, and independent score reconstruction. Four repeatedly examined
domains remain development evidence, not a fresh private test.
