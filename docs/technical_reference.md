# Benchsight

Research code for predicting the outcomes of unobserved AI-evaluation items from
subject attributes, item attributes, and a small budget of revealed responses.

Read [`CHALLENGE.md`](../CHALLENGE.md) before changing the evaluator or submission
interface. The official competition page and current Codabench starter kit take
precedence if their rules differ from the local reference.

For current prediction/training diagrams, equations, the variable glossary,
information gaps, and version history, see the living
[`architecture.md`](architecture.md). Experimental findings are recorded
separately in the [learning log](reports/competition_learning_log.md).

## Repository layout

- `src/` and `tests/`: Benchsight package and automated tests
- `scripts/`: runnable audits, report generators, and experiments
- `data/`: local Measurement DB data
- `docs/`: research references and generated reports
- `vendor/`: the official starter kit and reference baseline checkout
- `artifacts/`: generated experiment results and temporary render files

## Feature-trust follow-up

Stage A compares three subject functions and five item-trust
scales under nested benchmark validation. See the
[predeclared protocol](reports/feature_trust_plan.md) and
[V3 architecture](architecture.md#v3).

```bash
.venv-modeling/bin/python scripts/run_feature_trust.py
# Use --resume to continue a compatible interrupted run.
.venv-modeling/bin/python scripts/check_feature_trust.py
.venv-modeling/bin/python scripts/report_feature_trust.py --inner-residuals
```

The run uses the existing local frozen encoder and semantic cache. Outputs are
separate from V2 under `artifacts/results/feature-trust-a`. The checker audits
the controlled Stage A only; residual-led finer feature tests and conditional
interactions are additional work, not implied by a passing Stage A check.

Stage B partitions the original groups into 15 finer groups, tests residual-led
difficulty additions, and conditionally tests a small interaction using a
training-only shared-item gate. See the
[Stage B protocol](reports/feature_refinement_plan.md) and
[V4 architecture](architecture.md#v4).

```bash
.venv-modeling/bin/python scripts/run_feature_refinement.py
.venv-modeling/bin/python scripts/check_feature_refinement.py
.venv-modeling/bin/python scripts/report_feature_refinement.py
```

Outputs are separate under `artifacts/results/feature-refinement-b`. Auditing
the completed Stage A remains possible after adding unrelated Stage B modules:
the historical reader verifies every original source/data hash and uses the
original cache keys without rewriting its manifest.

## Item-generalization diagnostic

Stage C keeps the full-feature Rasch architecture fixed and separates subject
and item regularization. Five item penalties are tested on training inputs,
item-grouped holdouts in familiar domains, and nested whole-domain holdouts.
Exact duplicate text, all subjects, and repeated trials stay in one item group.
Matched-item comparisons and refitted item-blind controls help distinguish
weak fit, overfitting, and transfer failure. See the
[predeclared protocol](reports/item_signal_plan.md) and
[V5 architecture](architecture.md#v5).

```bash
.venv-modeling/bin/python scripts/run_item_signal.py
# Use --resume only with identical source/data/configuration.
.venv-modeling/bin/python scripts/check_item_signal.py
.venv-modeling/bin/python scripts/report_item_signal.py
```

Outputs are separate under `artifacts/results/item-signal-c`. This is a research
diagnostic; it does not replace or promote a submission model. The frozen local
encoder and native fractional outcomes are retained.
The [completed findings](reports/item_signal_results.md) show useful
familiar-domain item signal but poor transfer; nested item-penalty tuning does
not beat the retained anchor. All 84 fits and 114 evaluations passed audit.

## Local analysis environment

The modeling environment is kept separate from the pre-existing Hugging Face
download environment:

```bash
UV_PROJECT_ENVIRONMENT=.venv-modeling uv sync
```

Run the Measurement DB audit without loading traces or assets:

```bash
.venv-modeling/bin/python scripts/audit_measurement_db.py
```

Run all tests:

```bash
.venv-modeling/bin/python -m pytest
```

## Sanity baselines

The local research pipeline has three layers:

- `src/benchsight/data.py` loads every Measurement DB collection into linked
  canonical input and response tables. Fractional outcomes remain fractional;
  prediction-identical responses are summarized for fitting while every source
  response row is retained for scoring.
- `src/benchsight/simulator.py` constructs deterministic local 50/50 item
  splits, keeps repeated responses together, reveals one nested random label
  trajectory, and evaluates budgets `0/1/3/7/15/31`.
- `src/benchsight/baselines.py` implements constant, global, provider/family,
  cross-benchmark subject, empirical-mean, Beta-binomial, and regularized-logit
  offset baselines.

Run the full leave-one-benchmark-out baseline ladder with:

```bash
.venv-modeling/bin/python scripts/run_sanity_baselines.py --seeds 0,1,2
```

By default, training uses all native outcomes—including MMDocRAG fractional
quality scores—while held-out evaluation uses benchmarks marked categorical.
Use `--training-scope categorical` for a binary/categorical-only training
ablation, `--evaluation-scope all` for native-scale diagnostics, or
`--baselines NAME,NAME` to run a subset. Results are written beneath
`artifacts/results/sanity-baselines/` as:

- `budget_metrics.csv`: every subject–benchmark, seed, and label budget;
- `pair_alc.csv`: pair-equal Brier/ECE learning-curve summaries;
- `aggregate.csv`: macro results and budget-level means;
- `config.json`: the exact experiment configuration;
- `dataset_stats.json`: source revision and canonical row counts;
- `summary.md`: a compact human-readable comparison table.

The official server's private split salt cannot be reproduced locally. Fixed
local seeds provide methodologically equivalent splits for paired comparisons;
they do not claim to reproduce a formative or summative server draw.

## Feature Rasch and grouped ablations

The next model predicts
`sigmoid(intercept + ability(subject) - difficulty(item) + pair_offset)`.
Subject and item functions are sparse, regularized linear models. The pair
offset is a Gaussian-prior MAP update from the supplied acquired labels;
at budget zero it is exactly zero. Discrimination remains fixed at one.

Seven feature groups are implemented in `src/benchsight/features.py`:

| Group | Inputs and features |
|---|---|
| `subject_identity` | Name, provider, coarse family, recorded aliases/model config, explicit parameter size, name character n-grams |
| `subject_config` | Harness, version, reasoning effort, allowlisted run settings |
| `subject_time` | Release/access dates, elapsed model age, missingness |
| `item_words` | Word unigram/bigram TF-IDF, up to 8,000 terms |
| `item_chars` | Character 3–5-gram TF-IDF, up to 4,000 terms |
| `item_structure` | Length, digit/symbol fractions, code/LaTeX markers, simple task-format cues |
| `item_metadata` | Allowlisted language/domain/task/tool fields and short interactor names |

Text uses an 8,192-character head/tail window. Item-structure features retain
the full character count. Missing fields and unseen categories are supported.
Arbitrary IDs, response statistics, paper/competition identifiers, and unknown
metadata keys do not enter the features. `benchmark_id` is used only to match
acquired labels. Features are selected explicitly from the runtime input schema.

Run the default four categorical held-out benchmarks, three split seeds,
full model, seven refitted group removals, frozen-prior control, and sanity controls:

```bash
.venv-modeling/bin/python scripts/run_feature_rasch.py
```

Each fold fits its own vocabulary and IDF on training data only. Ablations remove
an entire group and refit all remaining coefficients from scratch. They share
splits, acquisition prefixes, regularization, and training-only feature encoders.
Importance is the paired change in held-out Brier, not coefficient magnitude.
Related groups can substitute for each other; removal deltas measure conditional
value and should be read alongside per-benchmark results.

The fitting loss is soft cross-entropy plus L2 (`0.001` by default), with equal
total weight for each subject–benchmark pair and response-count weighting within
each pair. Native fractional outcomes stay fractional; judge quality scores are
not treated as binomial sample counts. All-outcome training is the default;
use `--training-scope categorical` for the categorical-only comparison.

Results are under `artifacts/results/feature-rasch/`:

- `summary.md`, `aggregate.csv`, `budget_metrics.csv`, `pair_alc.csv`: performance
- `ablation_summary.csv`, `ablation_by_benchmark.csv`: removal-minus-full deltas;
  positive means the group helped
- `benchmark_metrics.csv`, `benchmark_alc.csv`, `stratified_alc.csv`: transfer,
  subject novelty, and missingness diagnostics
- `config.json`, `dataset_stats.json`, `fit_diagnostics.json`: reproducibility
- `full_model.joblib`, `model_manifest.json`: all-public-data full-feature fit

The final artifact uses all configured groups; the runner does not select a
winner using the held-out results. These are development ablations. Feature or
hyperparameter selection based on them needs nested or fresh validation before
claiming an unbiased improvement. The all-data artifact's training performance
is not an evaluation score.

To use the saved model with the competition's `[subject, item]` interface:

```python
# Run with PYTHONPATH=src in the modeling environment.
import joblib

model = joblib.load("artifacts/results/feature-rasch/full_model.joblib")
probability = model.predict_input([subject, item], labeled=None)
# With evidence: labeled=[[[subject, acquired_item], 0], ...]
```

For a smaller experiment, use `--groups subject_identity,item_words,item_structure`
and/or `--seeds 0`. `--no-ablations` runs only the full/static models and sanity
controls; `--no-final-fit` omits the final all-data artifact.

## Nested Rasch improvement study

The [five-stage study protocol](reports/rasch_improvement_plan.md) covers
prediction diagnostics, measurement-scope comparisons, nested calibration and
regularization tuning, uncertainty-aware adaptation, and conditional semantic
features. Run its first stage with:

```bash
.venv-modeling/bin/python scripts/run_rasch_study.py --stage diagnostics --predictions
```

Continue with `--stage measurements`, `tune`, `adapt`, or `semantic` and
`--resume`; `--stage all` executes the complete study. New results and compatible
checkpoints live in `artifacts/results/rasch-v2/`, preserving the original runs.
See the protocol for optional encoder preparation and cache provenance.

After the full run finishes, verify and summarize it with:

```bash
.venv-modeling/bin/python scripts/check_rasch_study.py --require-complete
OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false .venv-modeling/bin/python scripts/verify_rasch_runtime.py
.venv-modeling/bin/python scripts/report_rasch_study.py
```

The new study's key outputs are:

- `aggregate.csv`, `benchmark_alc.csv`, and `benchmark_metrics.csv`: selected
  procedures and controls, by domain and acquisition budget. Check fold counts;
  an in-progress one-fold result is not comparable with a four-fold aggregate.
- `selected_configurations.csv` and `matched_adaptation_comparisons.csv`: inner
  choices and controlled MAP/posterior comparisons. These are not outer scores.
- `group_ablations.csv` and `group_ablations_by_benchmark.csv`: matched, refitted
  removal-minus-selected ALC; positive means the removed group helped.
- `decision_summary.json`: improvement over Beta, cross-domain consistency, and
  descriptive pair-bootstrap uncertainty. Four public development domains do
  not establish performance on a new private domain.

Successful completion also produces `final_model.joblib` and
`final_model_manifest.json`, selected by cross-validation on all public domains
and then fitted on the chosen data scope. The final artifact is distinct from
the outer-fold models used to estimate performance. Load it with the same public
API as the original model:

```python
# Run with PYTHONPATH=src in the modeling environment.
import joblib

model = joblib.load("artifacts/results/rasch-v2/final_model.joblib")
probability = model.predict_input([subject, item], labeled=None)
```

Semantic artifacts require the prepared frozen encoder at the path recorded in
the manifest and the `semantic` dependency extra. Prediction uses local files
only; it does not download model weights. This is the local research artifact,
not a packaged competition submission. See the
[learning log](reports/competition_learning_log.md) for findings and limits.

### Development results

The completed outer evaluation covers four previously examined public domains,
140 eligible pairs, and three acquisition seeds:

| Procedure | Brier ALC | B0 | B31 |
|---|---:|---:|---:|
| Beta-binomial control | 0.204758 | 0.267267 | 0.170219 |
| Nested tuned MAP Rasch | 0.190367 | 0.217267 | 0.170293 |
| Full conditional-semantic procedure | 0.194398 | 0.228706 | 0.170589 |

The verified final artifact uses categorical-only training, semantic item
vectors plus structure, subject identity/configuration/time features, L2 `0.1`,
a 10x identity-group penalty, identity calibration, and MAP adaptation with
prior SD `1`. Its final-public selection score is not an outer evaluation score.
All 58 tests, the complete artifact audit, and 144 outer public-API comparisons
pass; offline prediction for a fresh item and unknown subject is also verified.

Lower is better. The full procedure improves the predeclared pair-equal ALC, but
only two domains improve and the aggregate gain reverses if Multi-SWE-Bench is
excluded. Budget-31 performance still slightly favors Beta. Semantic features
add only a small improvement over the adaptation-selection stage. These results
support further research, not a claim of robust private-benchmark superiority;
the earlier tuned stage is not selected retroactively using outer scores.
