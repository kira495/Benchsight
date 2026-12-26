# Stage B: finer features and gated interactions

Declared 2026-09-22 before Stage B results; now completed and independently audited.
See [results and conditional interaction decision](feature_refinement_results.md).
Builds on
[Stage A evidence](feature_trust_stage_a.md); conditional public-development
evidence, not a fresh benchmark test.

## Finer refitted removals

Partition the existing five groups without changing their values, scales or
penalties. The complete partition must reproduce the original fitted objective.

- Identity: exact names/aliases/config names; provider/family; reported size and
  its missingness; character morphology.
- Configuration: harness/version/scaffold/agent/tool fields; reasoning and token/
  step budgets; sampling settings.
- Time: release/access calendar values and missingness; age and age missingness.
- Item structure: length/truncation/missingness; formatting/density; task hints.
- Semantics: first-window, mean-window, last-window components (384 each).

This gives 15 groups. Each removal is independently refitted at unchanged L2;
identity children inherit the identity penalty multiplier. Do not renormalize
semantic vectors after removing a component.

## Difficulty additions motivated by residuals

Test three outcome-blind groups individually and jointly:

1. Visual requirements: explicit figure/image/table/screenshot references,
   extraction/OCR terms, Markdown image markers and image-file references.
2. Action/constraint requirements: navigation/interaction verbs, requirement
   words, numbered steps, repository/file references and testing terms.
3. Language: allowlisted item language metadata, with explicit missingness.

Counts are bounded/log-scaled; full text is scanned using fixed regexes, without
a new encoder or labels in feature extraction. These are testable proxies, not
claims that hidden context or genuine complexity has been measured.

Candidate backbones: full partition, 15 single removals, config/time-only and
no-subject controls, three single additions, all-three additions: 22 total.
Each backbone is compared at centered post-fit item scales 0, .5, 1.
Select additive configuration among these 66 candidates inside validation.
Fix all other Stage A anchor settings. The main selection metric remains pair-
equal whole-curve Brier ALC; also report budget 31, ranking, and per-domain results.
Ties within .0001 prefer no added groups, fewer retained groups, lower scale,
then a stable lexical ordering. Preserve strict minima and margins.

## Shared-item residual diagnostic and interaction gate

For each outer holdout, use only its remaining categorical domains. Generate
benchmark-held-out predictions for the fixed full additive anchor within these
domains. Residuals are native mean outcome minus predicted probability.

Match subjects on exactly the same visible item fields, not merely similar
task labels. Average repeats for a subject/item without treating them as
independent subjects. On shared items, compare the between-subject residual
difference for a descriptor against its complement. This cancels a constant
subject-pair bias and holds item composition equal between those two subjects.

Descriptors: code, math, web, document, image, URL hints; code fence; long text
(>8192 chars); short text (<2000 chars). Split matched items deterministically
into two halves using their content hash, independent of outcomes.

An eligible subject-pair/descriptor contrast needs at least five tagged and
five untagged shared items in each half. A contrast replicates when signs agree
and both absolute contrasts are at least .05. A benchmark/descriptor opens the
interaction trial if it has at least 20 eligible subject pairs involving at least
five subjects and replication fraction >= .65. Save all support counts, contrast
values, and gate decisions, including failures.

This is a conservative exploratory gate, not a significance test: subject pairs
overlap and are dependent. The gate never consumes the outer benchmark.

## Small interaction trial

Only when the gate opens, compare the selected additive model with three
regularized interaction candidates, holding its other settings fixed:

    logit = c* + f(s) - kappa*g(i) + h(s,i) + delta
    h(s,i) = a(s)^T W t(i)

Use seven numeric subject descriptors (reported size, release time, model age,
reasoning-effort availability, Agentless/SWE-agent/OpenHands harness flags) and
the nine task descriptors above. Center/scale with training-only statistics;
cap standardized subject values. At most 63 interaction coefficients, no
subject or item IDs, no hidden outcomes. Test interaction L2 multipliers
.01, .1, 1 relative to base L2 .1.

Item trust scales additive difficulty only, not the interaction. Acquired labels
continue updating one offset, not W. Choose additive versus interaction inside
the same inner validation, with ties preferring no interaction and stronger
interaction regularization. Save selection before outer scoring.

Export outer fixed full/removal/addition comparisons (full item scale), selected
additive and final gated procedures, and a separately selected all-public model.
Compare against Stage A on identical protocols. Audit nesting, complete grids,
all eligible gates and interaction trials, fitted feature partition, hashes,
repeated-response scoring, and public prediction API agreement.
