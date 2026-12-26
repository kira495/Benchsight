# Feature strategy

This document is the living feature plan for the Predictive AI Evaluation
Competition. It records candidate subject, item, subject–item, and adaptation
features; the theory motivating them; their implementation priority; and the
experiments needed to decide whether they transfer to unseen benchmarks.

The inventory is intentionally broad, but it is not a recommendation to place
every feature into one model immediately. Feature families should be added in
controlled stages and retained only when they improve benchmark-held-out,
pair-equal Brier ALC.

## Objective

For subject `s`, item `i`, and acquired evidence from benchmark `b`, predict:

```text
P(response = 1 | visible subject fields,
                   visible item fields,
                   acquired labels from subject–benchmark pair)
```

The feature system must support two distinct problems:

1. **Zero-label cold start:** predict a response on an unseen benchmark before
   any outcomes from the pair are available.
2. **Sparse-label adaptation:** update those predictions after `1`, `3`, `7`,
   `15`, and `31` acquired outcomes.

## Guiding model

A useful conceptual model is:

```text
logit(p_si) = global intercept
            + subject main effects
            + item main effects
            + observed subject–item interactions
            + latent subject–item interaction
            + acquired-label pair adjustment
```

More formally:

```text
logit(p_si) = μ
            + f_subject(x_s)
            + f_item(x_i)
            + x_sᵀ W x_i
            + u_sᵀ v_i
            + δ_sb
```

where:

- `x_s` contains visible subject features;
- `x_i` contains visible item features;
- `x_sᵀ W x_i` models explicit or learned observable interactions;
- `u_sᵀ v_i` is a multidimensional IRT-style latent interaction;
- `δ_sb` is a regularized subject–benchmark adjustment inferred from acquired
  labels.

This structure combines explanatory IRT, content-aware IRT, and cold-start
prediction with side information.

## Feature-use rules

### Runtime visibility rule

The final predictor may derive features only from fields available to
`predict()` and its `labeled` argument:

Subject fields:

```text
normalized_name
provider
release_date
access_date
harness
harness_version
reasoning_effort
subject_features_extra
```

Item fields:

```text
item_content
item_features
interactors
benchmark_id
```

`benchmark_id` may be used to group acquired labels with the current target. It
must not be treated as a semantic category learned from public benchmark names:
private IDs are anonymous and unseen.

Fields such as `subject_id`, `item_id`, reference answers, grader feedback,
traces, raw benchmark names, private outcomes, and MMDocRAG `test_condition`
are not competition-visible predictor inputs unless a future official interface
explicitly exposes them.

### External metadata rule

Externally sourced model facts require a separate experiment and compliance
review. They must be:

- permitted by the competition;
- available without identifying private subjects or benchmarks;
- frozen before submission;
- reproducible and disclosed in the technical report;
- equipped with a deterministic missing-value fallback.

The core submission should remain useful without external lookup.

### Leakage rule

Any response-derived feature must be computed out of fold. When benchmark `b`
is held out, no outcome from `b` may contribute to its zero-label features,
calibration, feature selection, or hyperparameter tuning.

## Priority system

| Priority | Meaning |
|---|---|
| P0 | Required normalization or direct visible feature |
| P1 | High-value deterministic feature for the first competitive model |
| P2 | Theory-driven interaction or moderately complex derived feature |
| P3 | Learned semantic or latent feature requiring its own ablation |
| P4 | Optional external/enriched feature requiring rule and provenance review |

## Subject feature inventory

### Raw and normalized metadata

| Feature family | Candidate features | Priority | Rationale |
|---|---|:---:|---|
| Raw provider | normalized provider string; provider category; provider tokens | P0 | Broad model lineage and development regime |
| Raw name | normalized name; word tokens; character n-grams | P0/P1 | Identifies family, generation, size and variants; character features handle unseen versions |
| Release date | parsed year/month/day; ordinal timestamp | P0 | Model generation and recency proxy |
| Access date | parsed timestamp; missing indicator | P0 | Evaluation-time context and model age |
| Harness | normalized harness; word/character tokens | P0 | Agent scaffold strongly affects tool and coding performance |
| Harness version | raw version; major/minor components; character n-grams | P1 | Captures scaffold capability changes and unseen versions |
| Reasoning effort | raw category; ordered encoding where meaningful; unknown category | P0 | Compute/reasoning allocation |
| Extra settings | raw text; parsed key/value pairs; word/character tokens | P0/P1 | May contain temperature, mode, tool or inference settings |
| Missingness | one indicator for every subject field | P0 | Missingness is systematic across collections and may carry information |

### Model identity and architecture parsed from visible text

| Candidate feature | Priority | Notes |
|---|:---:|---|
| Coarse family: GPT, Claude, Gemini, Llama, Qwen, DeepSeek, etc. | P1 | Keep unknown/unseen fallback |
| Generation/version tokens | P1 | Examples: 3.5, 4, 4.1, R1, V3 |
| Variant tokens | P1 | mini, nano, flash, pro, sonnet, opus, instruct, chat |
| Parameter-count value and log parameter count | P2 | Parse only when visible in name or extra fields |
| Parameter-size bucket | P2 | Tiny/small/mid/large/frontier; retain unknown |
| Mixture-of-experts indicators | P2 | Only when visible; do not infer unsupported facts |
| Reasoning-model indicator | P1 | Derived from explicit visible names/settings |
| Vision/multimodal indicator | P1 | Useful for document and image tasks |
| Code-specialized indicator | P1 | Useful for repository and programming items |
| Open-weight/proprietary indicator | P4 | Usually requires external metadata; isolate from core model |
| Architecture family | P4 | Optional external metadata unless explicit in visible text |
| Context-window size | P4 | Potentially valuable but commonly external |
| Training-data cutoff | P4 | External, incomplete and potentially unreliable |
| Native tool-use capability | P4 | External unless stated in harness/extra fields |

### Date and age features

| Candidate feature | Priority | Definition |
|---|:---:|---|
| Model age at evaluation | P1 | `access_date - release_date` |
| Log model age | P2 | `log1p(max(age_days, 0))` |
| Release recency | P1 | Timestamp or months relative to a fixed origin |
| Same-month access | P2 | Whether evaluation followed release immediately |
| Missing/invalid/negative age flags | P0 | Prevent parsing failures from silently becoming zero |

### Harness and inference-setting features

| Candidate feature | Priority | Rationale |
|---|:---:|---|
| Agentic-harness indicator | P1 | Separates plain prompting from agent workflows |
| CLI/coding-agent indicator | P1 | Likely important for software tasks |
| Browser/web-agent indicator | P1 | Likely important for interactive web tasks |
| Harness family and major version | P1 | More stable than exact version strings |
| Tool-enabled indicator | P1 | Parse from harness and extra settings |
| Reasoning-effort ordinal | P1 | none/low/medium/high where official semantics support it |
| Sampling temperature | P2 | Parse only if supplied |
| Top-p or other sampling settings | P2 | Parse only if supplied |
| Maximum-token setting | P2 | Potential interaction with task length |
| Parallel/subagent setting | P2 | Potential interaction with agentic tasks |
| Extra-setting count | P2 | Simple measure of configuration complexity |

### Response-derived subject features for training

These are allowed only when derived from public training outcomes and generated
out of fold for validation.

| Candidate feature | Priority | Rationale |
|---|:---:|---|
| Cross-benchmark latent ability | P2 | Better structured alternative to raw subject mean |
| Ability uncertainty/posterior variance | P2 | Downweights poorly observed subjects |
| Domain-specific ability vector | P3 | Math, code, document, web, tool use, reasoning |
| Performance stability across benchmarks | P3 | Distinguishes specialists from generalists |
| Response consistency across repeated trials | P3 | Captures reliability, when estimable without leakage |
| Fractional-score profile | P3 | Uses MMDocRAG and other continuous outcomes through scale-aware heads |
| Relative rank within public benchmarks | P3 | More comparable across differing response scales than raw rates |
| Temporal trend | P3 | Only if multiple visible configurations/dates support it |

## Item feature inventory

### Raw text representations

| Feature family | Candidate features | Priority | Rationale |
|---|---|:---:|---|
| Word TF-IDF | unigrams and bigrams; possibly selected trigrams | P1 | Strong sparse semantic/task baseline |
| Character TF-IDF | 3–5 or 3–6 character n-grams | P1 | Robust to code, identifiers, versions and unusual formatting |
| Hashing representation | word/character hashing | P1 | Bounded memory and unseen-vocabulary support |
| Head text | first bounded token/character segment | P1 | Preserves instructions and setup |
| Tail text | final bounded segment | P1 | Preserves questions, output constraints and tests often placed at end |
| Section-aware text | headings/instructions/context/question blocks | P2 | Avoids treating all prompt regions identically |
| Frozen semantic embedding | sentence/document embedding | P3 | Better semantic transfer across benchmarks than lexical overlap alone |
| Long-document embedding aggregation | chunk embeddings plus mean/max/attention pooling | P3 | Supports very long ResearchCodeBench-style items |

### Length and surface statistics

| Candidate feature | Priority |
|---|:---:|
| Character, byte, word, token, line and paragraph counts | P1 |
| Log-transformed length measures | P1 |
| Mean/max line length | P2 |
| Sentence count and average sentence length | P2 |
| Whitespace, punctuation and digit fractions | P1 |
| Uppercase and non-ASCII fractions | P2 |
| Code-character fraction | P1 |
| Markdown heading/list/table counts | P1 |
| Code-fence count and fenced-code length | P1 |
| URL, path, filename and identifier counts | P1 |
| Quoted-block and XML/JSON/YAML marker counts | P2 |
| Number of explicit sections | P2 |
| Repetition/compression proxy | P3 |
| Estimated reading/lexical complexity | P2 |

### Parsed `item_features`

| Candidate feature | Priority | Notes |
|---|:---:|---|
| Raw feature text and character n-grams | P0/P1 | Provides fallback for unknown formats |
| Parsed key/value pairs | P1 | Support `key=value`, JSON-like and delimiter formats |
| Key presence indicators | P1 | Generalizes even when values are unseen |
| Categorical values | P1 | Language, website, competition, paper, task type |
| Numeric values | P2 | Points, indices, counts, tiers, sizes |
| Feature count | P1 | Measures metadata richness |
| Malformed/unparsed indicator | P0 | Avoid silent loss |
| Missing indicator | P0 | Systematic across collections |

### Interactors and tools

| Candidate feature | Priority |
|---|:---:|
| Raw interactor text and n-grams | P0/P1 |
| Number of interactors/tools | P1 |
| Browser, shell, Python, code editor, search, retrieval indicators | P1 |
| Database/API/filesystem indicators | P1 |
| Other-agent or multi-agent indicator | P1 |
| Tool-category multi-hot vector | P1 |
| Interaction complexity score | P2 |
| Missing/empty interactor indicator | P0 |

### Task and domain taxonomy

These may be deterministic rules, supervised classifiers trained only on public
data, or frozen-model predictions. Keep the method and confidence visible.

| Candidate feature | Priority |
|---|:---:|
| Mathematics indicator and subtype | P1 |
| Coding/software-engineering indicator | P1 |
| Programming language | P1 |
| Web-navigation/interaction indicator | P1 |
| Document QA/RAG indicator | P1 |
| Visual/multimodal requirement | P1 |
| Factual-knowledge indicator | P2 |
| Logical-symbolic reasoning indicator | P2 |
| Data-analysis/statistics indicator | P2 |
| Scientific domain indicators | P2 |
| Safety/policy/social-reasoning indicators | P2 |
| Retrieval versus generation versus classification | P1 |
| Repair/debugging versus greenfield generation | P1 |
| Single-step versus multi-step/agentic | P1 |
| Closed-form versus open-ended response | P1 |
| Deterministically verifiable versus judge-scored task | P2 |
| Domain-classifier confidence/entropy | P3 |

### Response-format and instruction features

| Candidate feature | Priority |
|---|:---:|
| Multiple-choice indicator and option count | P1 |
| Binary/yes-no indicator | P1 |
| Numeric-answer indicator | P1 |
| Exact-format requirement | P1 |
| JSON/XML/table/code-output requirement | P1 |
| Citation/evidence requirement | P1 |
| Explanation/rationale requirement | P2 |
| Word/token/length constraint | P2 |
| Number of explicit constraints | P1 |
| Negation and exception count | P2 |
| Must/must-not/only/exactly language | P2 |
| Number of requested outputs/subtasks | P1 |
| Reference to tests or verification | P1 |
| Ambiguity/underspecification score | P3 |

### Code and repository-task features

| Candidate feature | Priority |
|---|:---:|
| Programming-language indicators | P1 |
| Repository/file count mentioned | P2 |
| Function/class/module count mentioned | P2 |
| Stack trace or error-message indicator | P1 |
| Patch/diff indicator | P1 |
| Test-writing/testing requirement | P1 |
| Debugging, implementation, refactor or documentation subtype | P1 |
| Dependency/build-system indicators | P2 |
| Concurrency/security/performance/database subtype | P2 |
| Estimated change scope | P2 |
| Existing-code context length | P1 |

### Math and reasoning features

| Candidate feature | Priority |
|---|:---:|
| Equation/symbol count | P1 |
| Number and operator density | P1 |
| Geometry/proof/combinatorics/algebra/calculus subtype | P2 |
| Proof requirement | P1 |
| Multi-part problem count | P1 |
| Estimated reasoning depth | P3 |
| Need for exact arithmetic | P2 |
| Need for external theorem/domain knowledge | P3 |

### Difficulty proxies

| Candidate feature | Priority | Caution |
|---|:---:|---|
| Content length and structural complexity | P1 | Difficulty is not monotonic in length |
| Constraint/subtask count | P1 | Validate by domain |
| Tool count and interaction horizon | P1/P2 | Requires visible tool information |
| Semantic distance from public training items | P3 | Avoid benchmark identity leakage |
| Nearest-neighbor public item difficulty | P3 | Must be computed within fold |
| Text-to-difficulty regression output | P3 | Must be out-of-fold |
| IRT item-difficulty estimate | P3 | Available only for public items; learn content mapping for cold start |
| Item-difficulty uncertainty | P3 | Important for unseen and unusual items |
| Judge-derived difficulty estimate | P4 | Use only as a noisy feature, never ground truth |

## Subject–item pair feature inventory

Pair features express whether a subject's capabilities match an item's demands.
They are likely more valuable than indefinitely expanding isolated main effects.

### High-confidence explicit interactions

| Subject side | Item side | Combined feature | Priority |
|---|---|---|:---:|
| Reasoning effort | Math/reasoning demand | reasoning-effort match | P1 |
| Reasoning-model indicator | Estimated reasoning depth | reasoning-capability match | P1 |
| Coding specialization | Coding task/language | code capability match | P1 |
| Agentic/coding harness | Repository task | harness–task match | P1 |
| Browser/web harness | Web-navigation item | web-agent match | P1 |
| Tool-enabled setting | Tool-required item | tool availability match | P1 |
| Multimodal model | Image/document requirement | modality match/mismatch | P1 |
| Context capability proxy | Item/context length | context pressure | P2/P4 |
| Maximum-token setting | Required output length | output-budget pressure | P2 |
| Model family | Task domain | family–domain interaction | P2 |
| Provider | Task domain | provider–domain interaction | P2 |
| Model generation/recency | Task type/complexity | generation–task interaction | P2 |
| Harness version | Interactor/tool type | scaffold compatibility | P2 |
| Parameter-size proxy | Complexity/reasoning depth | capacity–difficulty interaction | P2 |
| Public domain ability | Item domain demand | ability–demand match | P2/P3 |
| Reliability estimate | Open-ended/judged task | outcome-variance interaction | P3 |

### Learned interactions

| Feature | Priority | Description |
|---|:---:|---|
| Crossed categorical hashes | P2 | Hash conjunctions such as family×domain and harness×tool |
| Factorization-machine interactions | P3 | Learns sparse low-rank feature crosses |
| Bilinear subject/item representation | P3 | `x_sᵀ W x_i` with low-rank regularization |
| Multidimensional IRT relevance | P3 | Subject ability vector dotted with item demand vector |
| Neural cross network | P4 | Only if simpler interactions clearly saturate |
| Mixture-of-experts gate | P4 | Domain/task features select specialist predictors |

### Pair-level uncertainty features

| Candidate feature | Priority |
|---|:---:|
| Zero-label probability | P0 |
| Distance from 0.5 | P1 |
| Ensemble disagreement | P3 |
| Subject-ability uncertainty | P2/P3 |
| Item-difficulty uncertainty | P3 |
| Out-of-distribution distance for subject and item | P3 |
| Missing-feature burden | P1 |
| Prediction interval width/posterior variance | P3 |

## Acquired-label and adaptation features

These features are computed only from the `labeled` examples belonging to the
same visible subject and `benchmark_id` as the target.

| Candidate feature | Priority | Rationale |
|---|:---:|---|
| Number of acquired labels | P0 | Determines evidence strength |
| Success count and failure count | P0 | Sufficient statistics for beta-binomial update |
| Raw acquired mean | P0 | Diagnostic; too unstable alone at small budgets |
| Smoothed beta-binomial mean | P0/P1 | Strong current baseline |
| Pair logit offset | P1 | Adjusts item-specific priors while preserving ordering |
| Posterior offset variance | P2 | Controls shrinkage and prediction uncertainty |
| Residuals `label - zero-label prediction` | P1 | Detects pair-level miscalibration |
| Mean predicted difficulty of acquired items | P1 | Reveals whether selected evidence is representative |
| Difficulty-stratified residuals | P2 | Supports slope or multidimensional corrections |
| Acquired outcome variance | P2 | Pair reliability and heterogeneity |
| Successes by item domain/type | P2/P3 | Enables multidimensional adaptation with enough labels |
| Successes by tool/interactor regime | P2/P3 | Detects harness/task mismatch |
| Acquisition propensity/selection features | P2 | Needed when policy is non-random |
| Effective sample size under weighting | P2 | Prevents overconfident selection-corrected updates |
| Budget indicator | P1 | Allows budget-dependent shrinkage calibrated out of fold |

Do not use the temporal order of acquired labels as a capability signal unless
the acquisition policy makes that order meaningful. Candidate order is otherwise
randomized by the evaluator.

## Fractional-outcome strategy

Fractional Measurement DB responses are valid measurements, not malformed
labels. They should be used through an observation model that respects their
scale.

Recommended shared-latent approach:

```text
latent response tendency = subject/item model

binary benchmark head:
    P(Y=1) = sigmoid(a_b + c_b * latent tendency)

fractional benchmark head:
    E[S] = sigmoid(a_b + c_b * latent tendency)
```

MMDocRAG can contribute subject capability, item demand, and interaction signals
without treating a normalized five-dimension quality score as literally equal
to a binary correctness probability. Final probability calibration should be
validated on categorical held-out benchmarks.

## Recommended model branches

### Branch A: wide sparse observable model

- normalized categorical subject fields;
- deterministic numeric/date features;
- parsed item and subject extra fields;
- word and character TF-IDF/hashing;
- missingness indicators;
- selected explicit pair interactions;
- regularized logistic model.

Purpose: establish a strong, interpretable cold-start baseline.

### Branch B: explanatory IRT

- subject ability estimated from public responses;
- item difficulty estimated from public responses;
- subject-feature mapping to ability;
- item-feature mapping to difficulty;
- optional random residual effects during training;
- content-based predictions for unseen items and subjects.

Purpose: connect visible covariates to response-matrix structure.

### Branch C: content-aware multidimensional IRT

- domain-specific subject ability vector;
- item relevance/demand vector derived from content;
- zero-centered item difficulty;
- regularized low-dimensional interaction;
- scale-specific observation heads.

Purpose: model specialization and capability–demand match.

### Branch D: sparse-label adapter

- beta-binomial or logistic-offset posterior;
- budget-aware shrinkage;
- optional multidimensional correction after sufficient labels;
- selection correction if acquisition is non-random.

Purpose: retain the strong improvement already observed from within-pair labels.

### Final ensemble

Blend only predictions produced out of fold. Calibrate the blend using nested
benchmark-held-out validation. Preserve a deterministic local fallback using a
simple zero-label model plus pair-level posterior adaptation.

## Feature experiment sequence

### Stage 0: current sanity baselines

- constant `0.5`;
- global/provider/subject means;
- empirical mean adaptation;
- beta-binomial adaptation;
- subject-prior logit offset.

### Stage 1: main effects

| Experiment | Subject features | Item features | Pair interaction | Adaptation |
|---|---|---|---|---|
| S1 | metadata only | none | none | none |
| I1 | none | deterministic item features | none | none |
| T1 | none | TF-IDF/character text | none | none |
| SI1 | metadata | deterministic + text | none | none |
| SI1-A | metadata | deterministic + text | none | beta/logit adapter |

### Stage 2: controlled interactions

| Experiment | Added component |
|---|---|
| X1 | High-confidence explicit compatibility features |
| X2 | Crossed categorical hashing |
| X3 | Low-rank bilinear/factorization-machine interaction |
| X4 | Domain-specific subject ability × item domain demand |

### Stage 3: latent and semantic models

| Experiment | Added component |
|---|---|
| L1 | One-dimensional Rasch/explanatory IRT |
| L2 | Frozen semantic item embeddings |
| L3 | Multidimensional IRT |
| L4 | Content-aware item relevance and difficulty |
| L5 | Shared binary/fractional latent model |

### Stage 4: acquisition-aware adaptation

| Experiment | Added component |
|---|---|
| A1 | Random acquisition + scalar pair offset |
| A2 | Stratified random acquisition |
| A3 | Uncertainty/diversity hybrid |
| A4 | Selection-aware posterior correction |
| A5 | Multidimensional adaptation after 7–15 labels |

## How to decide whether a feature is useful

Do not select features from training fit, coefficient magnitude, or in-domain
row-random validation.

For each feature family, record:

1. change in budget-zero Brier;
2. change in full Brier ALC;
3. change at every label budget;
4. change on every held-out benchmark;
5. change in calibration ECE;
6. variation across split/acquisition seeds;
7. behavior on subjects whose exact normalized name was unseen in training;
8. runtime, memory and artifact-size cost.

Use matched folds and seeds for every comparison. Report:

```text
delta ALC = candidate ALC - reference ALC
```

Negative `delta ALC` is an improvement.

### Preferred importance methods

1. **Leave-one-feature-family-out ablation:** primary evidence.
2. **Add-one-family-at-a-time experiment:** measures incremental value.
3. **Permutation importance within held-out folds:** secondary diagnostic.
4. **Coefficient stability across folds:** useful for standardized linear models.
5. **Calibration and reliability slices:** detects confident harmful features.
6. **Name-exclusion ablation:** separates memorization from transferable ability.

Raw coefficient magnitude is not a reliable importance measure because scaling,
correlation, regularization and feature frequency all affect it.

## Regularization and capacity controls

The response table is large, but there are currently very few independent
benchmark domains. High-dimensional feature search can therefore overfit
benchmark artifacts.

Use:

- standardized continuous features;
- L2 or elastic-net regularization for sparse models;
- hierarchical shrinkage for rare providers, families and categories;
- low-rank constraints for pair interactions;
- dropout/weight decay only after simpler controls are understood;
- nested benchmark-level tuning;
- minimum-frequency thresholds or hashing for rare tokens;
- feature-family rather than individual-token selection;
- a fixed experiment registry to limit researcher degrees of freedom.

## Required ablations

Every serious candidate should include:

```text
subject features only
item features only
subject + item main effects
subject + item + explicit interactions
main effects + latent IRT interaction
full zero-label model without adaptation
full model with beta-binomial adaptation
full model with logit-offset adaptation
full model excluding exact normalized model name
binary-only training
binary + fractional shared-latent training
```

## Expected high-value features

Before experiments, the highest-priority hypotheses are:

1. item content/domain and task type;
2. subject–item capability/demand compatibility;
3. harness/tool compatibility;
4. reasoning effort × reasoning demand;
5. content-derived item difficulty;
6. multidimensional subject ability rather than a single subject mean;
7. pair-level acquired-label residuals and posterior adjustment;
8. explicit missingness and robust unknown-category handling;
9. semantic representations that transfer across benchmark vocabulary;
10. posterior uncertainty, especially at budgets 1 and 3.

These are hypotheses, not established rankings. They remain in the final system
only if benchmark-held-out evidence supports them.

## Features to treat cautiously

- exact public benchmark ID or benchmark name;
- exact item or subject IDs;
- reference answers unavailable at runtime;
- traces or grader feedback unavailable at runtime;
- raw public item difficulty without an out-of-fold cold-start mapping;
- exact model-name memorization without a name-exclusion ablation;
- external benchmark scores that may overlap or reveal prohibited information;
- LLM-generated difficulty scores treated as ground truth;
- hundreds of arbitrary polynomial crosses;
- target encoding calculated before the benchmark split;
- custom acquisition features without selection-bias analysis.

## Research foundations

- Fischer's Linear Logistic Test Model motivates expressing item difficulty as
  a combination of observable item characteristics:
  <https://doi.org/10.1016/0001-6918(73)90003-6>
- Explanatory IRT supports person covariates, item covariates, and doubly
  explanatory models:
  <https://pmc.ncbi.nlm.nih.gov/articles/PMC7428136/>
- Person-by-item covariate interactions and nonlinear effects can be modeled
  within explanatory IRT:
  <https://doi.org/10.1111/jedm.12410>
- CAIMIRA provides a content-aware, identifiable multidimensional IRT model that
  maps raw question content into item relevance and difficulty:
  <https://aclanthology.org/2024.emnlp-main.1201/>
- Inductive matrix completion provides a complementary cold-start perspective
  based on row and column side information:
  <https://arxiv.org/abs/1306.0626>

## Living decisions

Update this table when experiments settle a question.

| Decision | Current status | Evidence needed |
|---|---|---|
| Use pair-level Bayesian adaptation | Retain | Already supported by sanity baselines; continue testing with item-specific priors |
| Use exact normalized model name | Undecided | Experiment 002 tested the whole identity bundle; exact-name-only exclusion still needed |
| Use fractional outcomes | Promising | Shared-latent versus binary-only experiment |
| Use semantic embeddings | Untested | TF-IDF versus frozen-embedding comparison |
| Use multidimensional IRT | Untested | 1D versus low-rank benchmark-held-out comparison |
| Use custom acquisition | Untested | Must beat random across the entire learning curve |
| Use external model metadata | Optional/controlled | Rule review, provenance, missingness and ablation |

## Implemented Rasch baseline: 22 September 2026

The first scalar feature Rasch implementation is in
[`rasch.py`](../../src/benchsight/rasch.py), with the explicit seven-group contract
in [`features.py`](../../src/benchsight/features.py). Run it with
`scripts/run_feature_rasch.py`; configuration and usage are in the root README.

All seven leave-one-group-out variants are retrained from zero on each training
fold, then compared on matching held-out pairs and acquisition prefixes.
The first run finds the largest aggregate benefit from item structure and the
most consistent benchmark-level benefit from item words. Including the identity
or item-metadata bundle hurts the aggregate, though both help one benchmark.
Coefficient magnitudes are not used for feature selection.

See [Experiment 002](competition_learning_log.md#experiment-002-feature-rasch-with-refitted-group-ablations)
for scores and limitations. The full model is a reference implementation;
metadata removal is a development candidate requiring further validation.
