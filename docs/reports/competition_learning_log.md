# Competition learning log

This is the living record of what experiments teach us about the predictive AI
evaluation problem, how the competition behaves, and which ideas are most likely
to improve the final system. Add new entries after meaningful experiments.

The purpose is to preserve evidence, not just scores. Each conclusion should say
what was measured, what it suggests, what it does **not** establish, and which
experiment should follow.

## Current strategic picture

Among procedures evaluated on all four public domains so far, nested tuned MAP
Rasch has the lowest Brier ALC (`0.190367`), ahead of pair-level Bayesian
shrinkage (`0.204758`). The later adaptation-stage selection scores `0.194465`,
and the complete conditional-semantic procedure scores `0.194398`. Final
all-public-data selection, fitting, and verification are complete. The saved
artifact uses semantic item features, categorical-only training, L2 `0.1`, a
10x subject-identity penalty, identity calibration, and MAP adaptation with prior
SD `1`. The earlier tuned stage is not promoted retroactively using outer results.

Gains remain concentrated in cold start and Multi-SWE-Bench, with two domains
still worse than Beta and no clear budget-31 advantage. The existing lexical
item features often fail to rank item difficulty usefully. These are development
results on four previously examined domains, not an untouched final evaluation.
Sparse outcomes from the actual subject–benchmark pair remain essential.

This establishes a useful lower layer for the final system:

1. produce an item-specific zero-label prior;
2. adapt that prior conservatively using labels from the current pair;
3. measure every addition using benchmark-held-out, pair-equal Brier ALC.

The Experiment 001 baselines do not use item response theory or item content. They tell
us how much can be achieved with pair-level rates and adaptation before adding
item difficulty, discrimination, latent ability, or semantic features.

## Experiment 001: sanity baselines and sparse-label adaptation

### Question

Before building an IRT or content-aware model, how well do simple probability
baselines transfer to unseen benchmarks, and how much do acquired labels help?

### Protocol

- Dataset revision: `2338e6afea4dd6336e42b7b7bf3f7858398f4e15`
- Training outcomes: all available response scales
- Evaluation outcomes: categorical benchmarks
- Validation: leave one benchmark out
- Eligible evaluation pairs: 140 subject–benchmark pairs
- Local split/acquisition seeds: `0`, `1`, and `2`
- Curves evaluated: 420 pair–seed combinations
- Label budgets: `0`, `1`, `3`, `7`, `15`, and `31`
- Aggregation: equal weight per subject–benchmark pair and seed
- Primary metric: Brier ALC; lower is better

The local seeds reproduce the documented protocol but not the official server's
private split.

### Results

| Baseline | Brier ALC | B0 | B1 | B3 | B7 | B15 | B31 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Beta-binomial adaptation | 0.204758 | 0.267267 | 0.233895 | 0.207225 | 0.187287 | 0.176642 | 0.170219 |
| Subject prior + logit offset | 0.207316 | 0.271953 | 0.238589 | 0.209654 | 0.189244 | 0.177742 | 0.170746 |
| Empirical mean | 0.222751 | 0.250000 | 0.315071 | 0.224188 | 0.187311 | 0.177068 | 0.170232 |
| Constant 0.5 | 0.250000 | 0.250000 | 0.250000 | 0.250000 | 0.250000 | 0.250000 | 0.250000 |
| Provider/family mean | 0.258216 | 0.258216 | 0.258216 | 0.258216 | 0.258216 | 0.258216 | 0.258216 |
| Pair-equal global mean | 0.267267 | 0.267267 | 0.267267 | 0.267267 | 0.267267 | 0.267267 | 0.267267 |
| Cross-benchmark subject mean | 0.271953 | 0.271953 | 0.271953 | 0.271953 | 0.271953 | 0.271953 | 0.271953 |

Full artifacts:

- [`summary.md`](../../artifacts/results/sanity-baselines/summary.md)
- [`aggregate.csv`](../../artifacts/results/sanity-baselines/aggregate.csv)
- [`budget_metrics.csv`](../../artifacts/results/sanity-baselines/budget_metrics.csv)
- [`pair_alc.csv`](../../artifacts/results/sanity-baselines/pair_alc.csv)
- [`config.json`](../../artifacts/results/sanity-baselines/config.json)

### What we learned

#### 1. Test-time pair evidence is extremely valuable

The beta-binomial baseline improves from `0.267267` at budget 0 to `0.170219`
at budget 31. Labels from the actual subject–benchmark pair reveal the pair's
local difficulty far better than global or cross-benchmark averages.

Implication: test-time adaptation must be a first-class component of the final
system, not an optional add-on.

#### 2. Shrinkage matters most at the smallest budgets

The raw empirical mean becomes either `0` or `1` after one label and its B1
score worsens to `0.315071`. The beta-binomial prediction remains conservative
and obtains `0.233895`.

Implication: never use an unsmoothed acquired-label mean at early budgets. The
prior strength should be tuned using benchmark-held-out validation.

#### 3. Direct transfer of absolute success rates is unreliable

The global, provider/family, and cross-benchmark subject means all score worse
than constant `0.5`. A model's success rate on one benchmark is not on the same
absolute scale as its success rate on another benchmark.

Implication: subject identity and provider information may still be useful, but
they need benchmark-aware calibration, latent structure, or content-conditioned
interactions. Raw transferred means are not sufficient.

#### 4. Subject strength is not a single universal number

The cross-benchmark subject mean is the worst baseline (`0.271953`). Model
capability is multidimensional: a subject strong at math or document QA may not
have the same relative success rate on coding or web-agent tasks.

Implication: prefer multidimensional ability or subject–domain interactions over
a single global subject score.

#### 5. Pair-level adaptation currently dominates the subject prior

The subject-prior logit-offset model is slightly worse than the simpler
beta-binomial method. As labels accumulate, both converge near the same B31
score, suggesting that current subject priors add little reliable information.

Implication: improve the zero-label prior before making the adaptation mechanism
more complicated.

#### 6. The current adaptive baselines have an item-blind ceiling

By budget 31, empirical mean, beta-binomial, and logit-offset predictions all
converge near `0.170`. They mainly learn one success rate for the whole pair and
cannot distinguish easy from difficult evaluation items.

Implication: the next major opportunity is item-specific prediction using IRT,
item metadata, content features, or a combination of them.

#### 7. Constant 0.5 is a meaningful guardrail

Constant `0.5` always scores `0.25`. Several seemingly informed transferred
priors perform worse because they are confidently miscalibrated under benchmark
shift.

Implication: a new component must beat `0.5` and the adaptive baselines under
the exact held-out-benchmark protocol. More information does not automatically
produce a better probability estimate.

#### 8. The local best baseline is materially better, but still simple

Beta-binomial adaptation improves Brier ALC by about 18.1% relative to constant
`0.5`:

```text
(0.250000 - 0.204758) / 0.250000 = 18.1%
```

This is not an accuracy figure. It is a reduction in weighted squared
probability error.

### What this experiment does not prove

- It does not show that beta-binomial adaptation will win on the private test
  benchmarks.
- It does not test item response theory, item text, item metadata, embeddings,
  or learned item difficulty.
- It does not establish that subject metadata is useless; only that these raw
  mean-based uses of it transfer poorly.
- It does not compare custom acquisition against random acquisition.
- It does not determine the best way to use fractional Measurement DB outcomes.
- It does not reproduce the official server's private split.

### Next experiments suggested by the evidence

1. Implement a Rasch-style model with subject ability and item difficulty.
2. Evaluate whether subject attributes can predict ability for unseen subjects.
3. Evaluate whether item content and metadata can predict difficulty for a
   completely held-out benchmark.
4. Combine item-specific zero-label probabilities with the successful
   beta-binomial or logit-offset adaptation layer.
5. Compare binary-only training with shared latent training that uses fractional
   MMDocRAG outcomes through a scale-specific observation head.
6. Inspect results per held-out benchmark; do not rely only on the macro mean.
7. Keep random acquisition as the reference before testing uncertainty or
   diversity policies.

## Hypotheses currently worth pursuing

| ID | Hypothesis | Evidence status | Deciding experiment |
|---|---|---|---|
| H1 | Pair-specific test-time adaptation is essential | Supported by Experiment 001 | Retain adaptation in every later ablation |
| H2 | Conservative shrinkage beats raw means at small budgets | Supported by Experiment 001 | Tune prior concentration out of fold |
| H3 | Item-specific difficulty will break the B31 pair-rate ceiling | Not demonstrated by Experiment 002 | Better item representations and calibration |
| H4 | Ability must be multidimensional or domain-conditioned | Suggested | Compare 1D Rasch with low-rank/domain models |
| H5 | Fractional outcomes improve shared representations | Untested | Binary-only versus shared-scale training |
| H6 | Custom acquisition can beat random without biasing adaptation | Untested | Prefix-level acquisition ablation |

## Experiment 002: feature Rasch with refitted group ablations

Completed 22 September 2026.

### Question and protocol

Can visible subject attributes and item text provide transferable scalar ability
and difficulty, and which feature groups contribute after controlling for the
others?

- Same dataset revision, 140 categorical evaluation pairs, and seeds `0/1/2` as Experiment 001.
- Leave out each of four entire benchmarks; fit vocabulary, IDF and weights on training benchmarks only.
- Seven groups: subject identity, subject configuration, subject dates, item words, item character patterns, item structure, and item/tool metadata.
- Full Rasch plus seven independently refitted group removals: 32 fits, all converged.
- Frozen full-model predictions and constant/Beta-binomial controls use the same evaluation splits and acquired-label prefixes.
- Soft cross-entropy retains fractional targets. Within-pair trial counts are preserved while pairs have equal total weight.
- L2 penalty `0.001`; Gaussian pair-offset prior standard deviation `1.0`; both fixed before this run.
- Text is bounded to an 8,192-character head/tail window. IDs and response-derived columns are excluded from features.
- Model/source hashes are recorded with the final all-data artifact in `model_manifest.json`.

### Results

| Model | Brier ALC | B0 | B1 | B3 | B7 | B15 | B31 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Rasch without item metadata | 0.201902 | 0.250321 | 0.225796 | 0.204916 | 0.188947 | 0.178650 | 0.172079 |
| Beta-binomial reference | 0.204758 | 0.267267 | 0.233895 | 0.207225 | 0.187287 | 0.176642 | 0.170219 |
| Full feature Rasch | 0.214739 | 0.288816 | 0.250279 | 0.217418 | 0.194416 | 0.180750 | 0.172847 |
| Full Rasch without updates | 0.288816 | 0.288816 | 0.288816 | 0.288816 | 0.288816 | 0.288816 | 0.288816 |

Group importance below is **removal minus full model**, after refitting.
Positive means the group helped; this is not a coefficient-magnitude ranking.

| Removed group | Δ Brier ALC | Δ B0 | Benchmarks where including the group helped |
|---|---:|---:|---:|
| Item structure | +0.007799 | +0.025991 | 2/4 |
| Item words | +0.002561 | +0.007476 | 4/4 |
| Subject configuration | +0.001009 | +0.003181 | 2/4 |
| Subject dates | -0.000013 | -0.000102 | 2/4 |
| Item character patterns | -0.000864 | -0.001024 | 1/4 |
| Subject identity | -0.009049 | -0.026350 | 1/4 |
| Item metadata | -0.012837 | -0.038495 | 1/4 |

| Held-out benchmark | Full Rasch | Without item metadata | Beta-binomial |
|---|---:|---:|---:|
| Multi-SWE-Bench | 0.202617 | 0.180911 | 0.195640 |
| Real-WebAgents | 0.235090 | 0.233331 | 0.203174 |
| ResearchCodeBench | 0.228209 | 0.229207 | 0.228313 |
| SWE-Rebench | 0.262091 | 0.259548 | 0.263525 |

Full artifacts: [summary](../../artifacts/results/feature-rasch/summary.md),
[group deltas](../../artifacts/results/feature-rasch/ablation_summary.csv),
[per-benchmark deltas](../../artifacts/results/feature-rasch/ablation_by_benchmark.csv),
[configuration](../../artifacts/results/feature-rasch/config.json).

### What we learned

1. More feature groups did not produce a better transfer model. The full model
   loses to Beta-binomial; removing metadata improves it substantially.
2. Item words are the most consistent group by benchmark win count, while item
   structure has the largest positive pair-weighted removal effect. Structure
   still hurts on two benchmarks, so neither is a universal improvement claim.
3. The identity bundle (names, families, providers, aliases and size) hurts the
   aggregate but helps ResearchCodeBench. This experiment cannot attribute that
   effect specifically to exact names or to any other single member of the group.
4. The best tested removal improves ALC by about 1.4% relative to Beta-binomial,
   mainly through earlier budgets and Multi-SWE-Bench. At B31 it is worse:
   `0.172079` versus `0.170219`. We have not broken the item-blind baseline's
   high-budget ceiling.
5. Budget-zero transfer remains weak. Even the best removal's B0 (`0.250321`)
   is slightly worse than constant 0.5 (`0.250000`). Lexical content alone has
   not supplied a well-calibrated cold-start prior across these domains.
6. Pair updates reduce full-model ALC from `0.288816` to `0.214739`. The
   adaptation layer is carrying much of the useful performance.

### Limits and decision

Keep the full model as a reproducible reference and treat metadata removal as
the leading candidate for the next controlled comparison. The saved default
`full_model.joblib` is fitted with all seven groups; it is not a silently selected
winner. Fixed-hyperparameter group removals measure conditional predictive
value; correlated groups can substitute for one another.

These results use only four held-out benchmarks. Multi-SWE-Bench contributes
82/140 evaluation pairs; SWE-Rebench contributes one. New split seeds alone
will not remove feature-selection bias or establish transfer to new domains.

### Next experiment

Compare all-native-score versus categorical-only training, with and without the
item-metadata group, and tune regularization/calibration inside training folds.
Use nested benchmark validation for selection. A secondary identity-bundle
comparison should separate exact-name effects from shared family/configuration
features. Semantic embeddings or multidimensional ability are later hypotheses,
not explanations established by this run.

## Experiment 003: five-stage Rasch improvement study (complete)

The notes below preserve chronological checkpoints, including intermediate
in-progress states. See **Final artifact and completion audit** at the end of
this experiment for the completed deliverable and current verification status.

### Diagnostic reproduction completed

The new diagnostic evaluator has reproduced all 5,040 constant/Beta budget
rows from Experiment 002 to floating-point precision (maximum Brier difference
`6.7e-16`). It scores repeated responses exactly from counts, means, and
within-input variances. Per-distinct-input prediction Parquet files omit raw
task text. See `artifacts/results/rasch-v2/verification.json`.

Refitted full Rasch ALC is `0.214746`; no-item-metadata ALC is `0.201930`.
These differ from the original run by `0.000007` and `0.000028`, respectively.
The generalized group-penalty implementation changes floating-point summation;
L-BFGS termination therefore differs slightly. The inspected Multi-SWE-Bench
training objectives differ by about `2e-9`. These are numerical refits, not
bit-identical saved-model reproductions; retain both original and new numbers.

### What the diagnostics establish

For the no-item-metadata reference:

| Benchmark | Within-pair AUC | B31 item gain over flattened predictions |
|---|---:|---:|
| Multi-SWE-Bench | 0.4960 | -0.001063 |
| Real-WebAgents | 0.5482 | +0.000394 |
| ResearchCodeBench | 0.4224 | -0.004695 |
| SWE-Rebench | 0.5507 | +0.001910 |

All evaluated pair/seed AUCs were defined. AUC is unchanged by the scalar MAP
offset, which preserves within-pair ranking. Positive item gain means retaining
item-specific variation beats replacing predictions by their response-weighted
pair mean. This comparison does not use labels to choose the flattened value.

There are two distinct observed problems:

1. Large B0 pair-rate errors, particularly on Real-WebAgents and Multi-SWE-Bench.
2. Unhelpful or reversed item ranking on Multi-SWE-Bench and ResearchCodeBench.

Calibration can address probability scale but cannot reverse poor ranking when
its slope remains positive. Better measurement transfer or representations may
be necessary. These are motivations for the next stages, not established causes.

### Implementation and remaining work

The runner implements the four-way scope/metadata comparison, nested tuning,
training-only calibration cross-fits, MAP/posterior adaptation, conditional
frozen semantic groups, and refitted outer-selected group removals. The complete
synthetic end-to-end test includes forced semantic gating and final-model save/
load. At this checkpoint, 49 tests pass. The real remaining stages are running;
no selected-model improvement or final winner is claimed yet.

### Four-way measurement-scope comparison completed

| Training scope | Item metadata | ALC | B0 | B31 |
|---|---|---:|---:|---:|
| All native scores | Included | 0.214746 | 0.288837 | 0.172848 |
| All native scores | Removed | 0.201930 | 0.250406 | 0.172081 |
| Categorical collections | Included | 0.195774 | 0.230957 | 0.171576 |
| Categorical collections | Removed | 0.193690 | 0.223602 | 0.172065 |

The categorical-only/no-metadata condition improves cold start and aggregate
ALC at these fixed settings, but still trails Beta at B31 (`0.170219`). Its
per-benchmark ALC is `0.177774`, `0.197818`, `0.228248`, and `0.320183` for
Multi-SWE-Bench, Real-WebAgents, ResearchCodeBench, and SWE-Rebench respectively.
The single SWE-Rebench pair is substantially worse than under all-data training
(`0.259550`), so this is not uniformly better transfer.

This tests pooling heterogeneous targets under one shared observation mapping;
it does not establish that fractional scores are invalid or that auxiliary
collections would be unhelpful with separate measurement heads. Both training
scopes remain in the nested search. These fixed-condition development results
must not be confused with performance of the subsequently selected procedure.

The diagnostic decomposition further separates the improvement mechanisms.
Without item metadata, categorical-only training changes Real-WebAgents B0
Brier from `0.332669` to `0.220793` and squared pair-mean bias from `0.159630`
to `0.046102`, while AUC drops from `0.5482` to `0.4993`. On Multi-SWE-Bench,
B0 Brier improves from `0.229915` to `0.217175`, but AUC falls from `0.4960` to
`0.4877`. ResearchCodeBench AUC improves from `0.4224` to `0.4619`, still below
chance. Thus the lower aggregate ALC does not establish better transferable
item difficulty. Calibration and item discrimination remain separate targets.

### First nested selection and semantic gate

With Multi-SWE-Bench excluded from selection, the 320-configuration MAP search
selected categorical training, metadata included, affine calibration, L2
`0.01`, and prior SD `1`. Its inner ALC was `0.212616`. Comparing the three
shortlisted backbone/calibration combinations with posterior averaging selected
L2 `0.0001`, affine calibration, prior SD `1`, and posterior adaptation, with
inner ALC `0.212110`. These scores describe the three inner validation domains,
not performance on Multi-SWE-Bench or the final selected procedure.

The selected adaptation model's per-inner-benchmark B31 item gains were
`+0.002092`, `-0.002942`, and `-0.006341`. The predeclared semantic gate therefore
triggered. No outer outcomes were used for that decision.

The frozen `intfloat/multilingual-e5-small` encoder is now prepared at revision
`614241f622f53c4eeff9890bdc4f31cfecc418b3`, with checksums for its 12 downloaded
assets. A real offline smoke check passed on short text and a 172,070-character
input, producing finite normalized 1,152-dimensional pooled features and exact
disk-cache reuse. The unchanged 49-test suite also passes with the optional
encoder dependencies installed. The remaining outer searches and semantic
comparisons are still in progress.

### Nested tuning stage completed (before posterior/semantic selection)

All four 320-configuration tuning searches completed without invalid candidates.
The selected MAP procedure has ALC `0.190367`, B0 `0.217267`, and B31 `0.170293`.
Beta remains `0.204758`, `0.267267`, and `0.170219`, respectively. Thus tuning
improves the primary metric and cold start, but has not clearly beaten the
item-blind reference at the largest budget.

| Outer benchmark | Tuned MAP Rasch ALC | Beta ALC |
|---|---:|---:|
| Multi-SWE-Bench | 0.168339 | 0.195640 |
| Real-WebAgents | 0.199984 | 0.203174 |
| ResearchCodeBench | 0.237443 | 0.228313 |
| SWE-Rebench | 0.287344 | 0.263525 |

The gain is not uniform: two domains improve and two worsen, with the aggregate
gain dominated by Multi-SWE-Bench's 82 pairs. A benchmark-balanced comparison
slightly favors Beta at this stage. This is an important transfer limitation,
not evidence that the metric should be changed after looking at the results.

Training scope is also not a universal choice: inner selection chooses
categorical-only training for Multi-SWE-Bench and SWE-Rebench, but all native
scores for Real-WebAgents and ResearchCodeBench. Three of four folds select
affine calibration. The planned adaptation and semantic stages continue without
changing their search spaces based on these outer results.

### Nested adaptation stage completed

All four 30-candidate adaptation comparisons completed without invalid
candidates. The selected procedure scores ALC `0.194465`, B0 `0.228820`, and
B31 `0.170609`: better than Beta in ALC, but worse than the tuned MAP stage.
Three folds retain their MAP configuration. Only the Multi-SWE-Bench outer
procedure selects posterior averaging, and its heldout ALC worsens from
`0.168339` to `0.175335`.

That selection also changes L2 from `0.01` to `0.0001`, so the outer regression
cannot be attributed to posterior averaging alone. This is evidence about the
joint selection procedure, not a controlled claim that averaging itself is
inferior. No outer-driven fallback was added: semantic comparisons continue
from the inner-selected adaptation configurations as predeclared.

The matched adaptation report now compares MAP and posterior averaging with
backbone, calibration, and prior held identical for all 60 outer-procedure
inner-validation comparisons. At each procedure's selected configuration,
posterior-minus-MAP inner ALC is `-0.000475` for the Multi-SWE-Bench holdout,
`+0.000559` for Real-WebAgents, `+0.000314` for ResearchCodeBench, and `+0.000726`
for SWE-Rebench. This explains why inner selection favors averaging only in the
first procedure; it does not establish its controlled effect on outer outcomes.

The tuned MAP artifacts passed 48 real public-API checks across all four
benchmarks and budgets 0, 1, and 31, with exact agreement against saved study
probabilities. The full unit suite now has 53 passing tests, including extreme
logits and contradictory all-success/all-failure evidence.

### First semantic outer fold and grouped removals completed

The Multi-SWE-Bench selection adds frozen semantic features to the lexical
representation, retaining the adaptation-stage scope, metadata, L2, calibration,
and posterior settings. Its heldout ALC changes from `0.175335` to `0.175214`;
B31 item gain remains slightly negative (`-0.000059`). This is a small gain,
not evidence that the representation now learns useful transferable item ranking.

All eight refitted group removals completed for this fold. Removal-minus-selected
ALC is `+0.000121` for semantic features, `+0.002070` for word features,
`+0.001529` for structure, and `+0.000653` for item metadata. Removing character
features (`-0.002340`), subject configuration (`-0.003853`), subject identity
(`-0.002075`), or subject time (`-0.000549`) improves this outer fold. These are
matched comparisons over the same 246 pair/seed curves, not full four-domain
results or a basis for changing the predeclared selection procedure.

The first semantic model passed 12 real public-API checks with maximum absolute
prediction disagreement `2.8e-17`. The completion audit now also requires every
selected feature group's matched removal and its separate converged model fit;
all eight completed real-data removals pass that audit. Other semantic outer
folds and the final all-public-data selection remain in progress.

### Numerical exclusions during the second semantic search

The Real-WebAgents outer procedure encountered five invalid candidates sharing
the same all-data, no-item-metadata, lexical-plus-semantic backbone with L2
`0.001` and affine calibration (one candidate for each prior SD). A read-only
reproduction from cached logits locates the failure in calibration for the
ResearchCodeBench inner fold: 62,812 finite calibration inputs, logits from
`-0.923421` to `1.802406`. L-BFGS reports `ABNORMAL` after ten iterations at
intercept `-1.358871`, slope `0.428096`, and maximum absolute gradient
`1.10e-8`, just above the configured `1e-8` stopping threshold.

This is consistent with numerical convergence near the threshold, not malformed
targets or divergent coefficients. Nevertheless, the unchanged procedure rejects
these candidates; no tolerance change, manual acceptance, or silent fallback was
introduced. Their exclusions remain in `candidate_failures.json`. Interpret the
search as selection among successfully fitted candidates, not proof that every
configuration's optimum was scored. The remaining configurations continue.

### Second and third semantic outer procedures completed

For Real-WebAgents, inner selection replaces word/character features with frozen
semantic vectors while retaining all-data training, no item metadata, L2 `0.1`,
affine calibration, prior SD `1`, and MAP adaptation. Outer ALC improves only from
`0.199984` to `0.199936` (Beta: `0.203174`). Within-pair AUC increases from
`0.621109` to `0.647223`, but the B31 item gain is still only `0.000221`.
Better ranking here does not translate into a substantial probability-scoring
gain under the selected shrinkage and calibration.

All five selected-group removals completed over the same 78 pair/seed curves.
Removal-minus-selected ALC is approximately `+0.000039` for semantic vectors and
`+0.001000` for structure. Subject configuration and time contribute `+0.000104`
and `+0.000268`; removing subject identity improves ALC by `0.000105`. These
conditional ablations do not justify selecting groups from the outer outcomes.

For ResearchCodeBench, the semantic gate does not trigger: its three inner
benchmark item gains are all positive and average `0.001018`, just above the
predeclared threshold. The procedure therefore retains the lexical adaptation
model and its outer ALC `0.237443`, still worse than Beta's `0.228313`. Its six
group removals are complete. The gate passing on training domains does not prove
that item signal transfers to the heldout domain.

Both newly completed procedures passed 12 public-API checks each with exact
agreement against saved probabilities. Three semantic-stage outer procedures
are complete; SWE-Rebench and final all-public-data selection remain in progress.

### Complete four-domain procedure and grouped ablations

All four outer procedures and all 24 required group-removal refits are complete.
The separate final public-data selection and fit are now complete as well.

| Procedure | Brier ALC | B0 | B31 |
|---|---:|---:|---:|
| Beta control | 0.204758 | 0.267267 | 0.170219 |
| Nested tuned MAP | 0.190367 | 0.217267 | 0.170293 |
| Nested adaptation selection | 0.194465 | 0.228820 | 0.170609 |
| Full conditional-semantic procedure | 0.194398 | 0.228706 | 0.170589 |

The full procedure improves the primary pair-equal metric by `0.010361` over
Beta, with positive improvements for all three seeds and 101 of 140 pairs after
averaging seeds. But only two of four benchmarks improve: `+0.020426` on
Multi-SWE-Bench, `+0.003238` on Real-WebAgents, `-0.009130` on ResearchCodeBench,
and `-0.025558` on SWE-Rebench. Improvement means Beta ALC minus Rasch ALC.
Removing Multi-SWE-Bench from the comparison reverses the gain (`-0.003869`);
benchmark-balanced improvement is also negative (`-0.002756`).

The stratified pair bootstrap interval for improvement is `[0.006268, 0.014637]`.
It describes pair uncertainty inside these observed domains, not uncertainty
about new-domain transfer; SWE-Rebench contributes only one pair. The primary
metric remains pair-equal, as predeclared. We do not change the metric or select
an earlier stage retroactively to make the result look stronger.

SWE-Rebench's inner-selected semantic replacement worsens its outer ALC from
`0.287344` to `0.289083`. Overall, the semantic stage gains only `0.000067` over
adaptation selection. More complex representations did not resolve the main
transfer limitation in this study, and the full procedure still trails Beta
slightly at budget 31.

Grouped-removal findings use matched pairs/seeds and different coverage where
selection retained different groups:

| Removed group | Removal minus selected ALC | Outer folds |
|---|---:|---:|
| Subject identity | -0.002663 | 4 |
| Subject configuration | -0.002709 | 4 |
| Subject time | +0.000166 | 4 |
| Item structure | -0.000300 | 4 |
| Item words | +0.001609 | 2 |
| Item characters | -0.001947 | 2 |
| Item metadata | +0.000653 | 1 |
| Item semantic vectors | +0.000096 | 3 |

Negative means the removal improved ALC. These aggregate conditional effects are
not a universal feature ranking: group coverage differs, effects vary by domain,
and correlated groups can substitute for each other. The strong development
case for testing less subject-identity/configuration dependence is a next-study
hypothesis, not authorization to choose groups from these outer labels.

### Final artifact and completion audit

The final all-public selection ran the complete 320-configuration tuning grid,
30 adaptation comparisons, and 81 semantic-stage candidates (the lexical
reference plus 80 semantic alternatives). It selected categorical-only training,
semantic vectors replacing word/character features, no item metadata, L2 `0.1`,
identity-group penalty multiplier `10`, identity calibration, MAP adaptation,
and prior SD `1`. Its cross-validation selection ALC is `0.186558`; this is
**not** an outer performance estimate. Use `0.194398` for the measured full
procedure's outer development ALC.

The final fit converged in 26 iterations on 73,143 canonical inputs and 136,282
response rows from 147 training pairs. Training includes pairs below the
80-item evaluation threshold, so this count appropriately exceeds the 140
eligible evaluation pairs. Retained groups are subject identity, subject
configuration, subject time, item structure, and frozen item-semantic vectors.

The artifact is
[`final_model.joblib`](../../artifacts/results/rasch-v2/final_model.joblib), with
[`final_model_manifest.json`](../../artifacts/results/rasch-v2/final_model_manifest.json).
Its SHA-256 is `4deff1add666a01a4e2f51762964289c2d888d4064a63f4453c2c627af6f0a29`.
The small serialized model references the prepared local frozen encoder; it is
not a standalone competition submission package. The README documents loading
and the required optional dependencies and encoder files.

Completion evidence:

- 58 tests pass, including leakage isolation, soft-label/repeated-response
  scoring, posterior integration, failure persistence, resume, and forced
  semantic end-to-end coverage.
- `check_rasch_study.py --require-complete` passes: all five nested selections,
  predeclared grids/gates, selection-to-export matching, training-only calibration
  provenance, source/artifact hashes, selected prediction Brier reconstruction,
  and 24 independently fitted matched group removals.
- `verify_rasch_runtime.py` passes 144 public/batch API comparisons across all
  three selected stages and four domains at budgets 0, 1, and 31. Maximum error
  is `2.8e-17`. The final model handles the 155,658-character real item and a
  new 104-character item with an unknown subject and a fresh semantic cache,
  using offline, local-files-only model loading.
- All 12 frozen encoder asset hashes match the recorded immutable revision.
- All 1,995 unique candidate-score records are retained; five numerically failed
  candidates were excluded and documented. No final-public candidate failed.
- Reports include 75 matched MAP/posterior comparisons, full learning curves,
  per-domain results, group-removal deltas, failure records, and descriptive
  within-domain uncertainty.

### Decision and next research question

Keep the completed Rasch procedure as an improved local research baseline on
the predeclared primary metric, alongside Beta as the robust item-blind control.
Do not interpret the observed aggregate gain as broad transfer success, or the
semantic stage as a breakthrough: two domains worsen and the high-budget gap
remains. The next focused experiment should test stronger removal/shrinkage of
subject identity/configuration inside nested selection and more reliable
item-difficulty signal before introducing 2PL or multidimensional capacity.
That follow-up is not implemented as part of this five-stage study.

Protocol: [five-stage plan](rasch_improvement_plan.md).

## Feature trust follow-up — Stage A (2026-09-22)

The controlled three-subject-function by five-item-scale experiment is complete.
Its matched full-feature anchor has ALC 0.186558; inner subject selection gives
0.186465 and subsequent inner item-trust selection gives 0.186405. Shrinkage
slightly worsens budget-31 Brier. No-subject/full-item (0.187902) is worse than
the full-subject anchor, so earlier identity-removal evidence does not justify
deleting subject information indiscriminately.

The final public-data candidate selects config/time and zero item effect,
saved separately from V2. Results are conditional development evidence because
the fixed V2 anchor was chosen on these already examined public domains.

Training-side residual diagnostics reveal task-hint and subject variation, but
do not yet establish transferable interactions. The finer-group, difficulty-
feature, and conditional interaction stages remain unfinished.

See [full Stage A entry](feature_trust_stage_a.md) for tables, limitations,
residual evidence, and verification; [protocol](feature_trust_plan.md) for the
full remaining objective. Architecture recorded as [V3](../architecture.md#v3).

## Feature refinement follow-up — Stage B complete (2026-09-22)

Completed the 15-way feature partition, refitted removals, three residual-led
difficulty additions, shared-item residual checks, and gated selection procedure.
Stage B ALC is 0.186518 versus Stage A's 0.186405: the larger procedure did not win.
Dates/age helped; broad task-keyword cues often hurt; added action counts usually
hurt; visual and language additions gave small conditional gains.

All five real-data interaction gates closed under the declared split-half support
criterion. A 63-coefficient interaction is implemented and tested synthetically,
but no real-data interaction trial was warranted by this protocol. That is not
evidence that all interactions are useless.

74 tests pass; Stage A was re-audited and Stage B's 88 fixed outer refits, five
selection/gate contexts, final export and 96 real public predictions passed audit.
The requested research sequence is complete without a claim of competition success.
Keep Stage A as the better selected development control; do not silently promote
Stage B or select a fixed arm using its outer results.

See [full Stage B findings](feature_refinement_results.md),
[protocol](feature_refinement_plan.md), and [V4 architecture](../architecture.md#v4).

## Item generalization and separate regularization — Stage C (2026-09-23)

### Question and protocol

Does difficulty fail at training fit, unseen items in familiar domains, or new
domains? Is shared regularization suppressing the item function? Keep Stage A's
full features and prediction equation fixed; use subject L2 0.1 and five item
penalties from 0.0001 to 1. Five item-group folds plus four nested domain holdouts;
preserve all subjects/repeats/variants per item and group exact text duplicates.
Refit subject-only controls and compare centered-flat predictions. Native outcome
handling and the six-budget acquisition evaluator remain unchanged.

### Findings

At item L2 0.0001, training item AUC is 0.722191, familiar-domain unseen-item AUC
0.624736, and matched unseen-domain AUC 0.495817. Item-variation Brier gains are
+0.020961 / +0.005550 / −0.010163. Restricting to the 140 acquisition-eligible
pairs preserves the conclusion. Thus useful local signal exists; weak penalties
expose it but also expose poor transfer. Some within-domain overfitting remains.

Nested item-penalty tuning scores 0.187586 ALC, worse than the fixed anchor's
0.186558 and Stage A's 0.186405. Three inner selections choose L2 1; the fourth
chooses 0.01, which fails to transfer well to ResearchCodeBench. The separately
refitted subject-only control scores 0.186194, a small descriptive advantage;
it is not retroactively promoted using outer results.

### Decision and limitations

No new architecture or submission export. Next proposed study: refit structure
only, semantics only, and both at weak versus anchor regularization to identify
which item representation contributes useful local signal and transfer failure.
Earlier strong-penalty ablations do not settle that question. If neither transfers,
investigate training-only relative-difficulty supervision/nuisance offsets before
adding nonlinear or multidimensional capacity. These are hypotheses, not executed
follow-ups. Four previously examined domains, shared familiar subjects, differing
training sizes, and possible near-duplicates limit generalization claims.

### Verification

81 tests pass. All 84 fits converged; 114 evaluation configurations were audited.
134,946 independent score checks reconstruct within 1.8e-15; 252 public-API checks
match exactly. The old anchor matches within 2.8e-17 ALC and all historical
source/artifact hashes are unchanged. See [results](item_signal_results.md),
[protocol](item_signal_plan.md), [V5](../architecture.md#v5), and
[audit](../../artifacts/results/item-signal-c/verification.json).

## How to add future entries

Copy this structure for each meaningful experiment:

```markdown
## Experiment NNN: short descriptive name

### Question
What uncertainty or hypothesis is this experiment testing?

### Protocol
- Dataset revision:
- Code revision:
- Training/evaluation scope:
- Held-out unit:
- Seeds:
- Metric and aggregation:

### Results
Include the primary metric, budget curve, uncertainty, and per-benchmark view.

### What we learned
Separate direct observations from interpretations.

### What this experiment does not prove
Record limitations and plausible alternative explanations.

### Decision
State what changes in the system or research plan.

### Next experiment
Name the smallest experiment that resolves the next uncertainty.
```

## Principles for using this log

- Record negative results; they prevent repeated dead ends.
- Distinguish a measured fact from a plausible explanation.
- Compare methods on identical folds, splits, seeds, and pair weighting.
- Keep per-budget and per-benchmark results, not only one aggregate number.
- Do not promote a method based only on in-domain or row-random validation.
- Prefer the smallest model that demonstrates a reproducible improvement.
- Treat private formative feedback as a sanity check, not a source for recovering
  hidden benchmarks, subjects, or labels.
