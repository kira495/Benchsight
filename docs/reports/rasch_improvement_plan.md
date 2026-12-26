# Feature Rasch improvement study

## Question

Can better calibration, shrinkage, and item representations improve transfer
before introducing item discrimination or multidimensional ability?

The five stages are diagnostics, measurement-scope comparison, nested tuning,
posterior adaptation, and conditionally triggered frozen semantic features.
The executable entry point is `scripts/run_rasch_study.py`.

## Fixed protocol

- Outer folds: the four categorical benchmarks; all outcomes retain their native values.
- Seeds: 0, 1, 2; nested budgets: 0, 1, 3, 7, 15, 31.
- Primary objective: equal-pair Brier ALC, not equal-response or equal-benchmark ALC.
- Training scopes: all benchmarks versus categorical collections only. Never
  filter individual fractional scores into a purported categorical collection.
- Features: full versus item-metadata removal; no learned benchmark-ID features.
- L2: 0.0001, 0.001, 0.01, 0.1. Identity/metadata penalty multiplier: 1 or 10.
- Calibration: identity or affine logit calibration; intercept bounds [-4,4],
  positive slope [0.25,4], 0.001 penalty towards identity. Pair-equal soft BCE fit.
- Gaussian pair-offset prior SD: 0.25, 0.5, 1, 2, 4.
- Adaptation: MAP versus posterior predictive integration, absolute prediction
  error target 1e-6. Numeric failure invalidates a candidate, never silently
  substitutes a MAP prediction.
- Among candidates within 0.0001 of the minimum ALC, prefer MAP, identity
  calibration, stronger L2, stronger group penalty, then canonical config order.

## Nested selection and calibration

For outer heldout D, all selection uses the remaining categorical benchmarks.
For an inner validation C, model features and weights exclude both C and D.
For calibration evaluated on C, training predictions on A come from a model
excluding A, C and D. Calibration on that training partition must not use a
model that has seen C upstream. Auxiliary collections occur only in all-scope
training. Training/cache provenance records the actual benchmark IDs.

Select three distinct backbone/calibration configurations by their best MAP
prior score, then compare both adaptation methods and all prior strengths.
Persist selection before scoring the corresponding outer fold.

The four public domains were previously examined. Nesting prevents new leakage,
but does not turn these development domains into an untouched final test set.

## Diagnostics

Repeat the original full/no-metadata/constant/Beta results first. Record
per-pair mean predictions and outcomes, within-pair AUC with coverage, flattening
gain, and exact response-weighted decomposition:

`Brier = outcome variance + squared mean bias + prediction variance - 2 covariance`.

Repeated-response means and variances are sufficient for exact Brier; the
variance term must not be discarded. Count weighting is within a pair only.
The oracle intercept diagnostic matches the observed pair mean; it is NOT a
Brier-optimal oracle and NEVER participates in candidate selection.

## Semantic gate and features

Use only the chosen adaptation model's inner validation predictions. Item
prediction is considered useful if mean per-benchmark B31 flatten-minus-item
Brier is at least 0.001 and positive on at least half the inner benchmarks.
Otherwise compare lexical, lexical plus semantic, and semantic replacing word
and character groups. Retain structure and the selected subject/metadata groups.
Hold training scope, group penalty, and adaptation method; retune L2, calibration,
and prior from the same grids.

Frozen encoder: `intfloat/multilingual-e5-small`, pinned to the immutable revision
resolved during explicit preparation. See the [upstream model card](https://huggingface.co/intfloat/multilingual-e5-small).
Use `query:` prefix, masked mean pooling, normalized 384-dimensional vectors.
For long text, at most eight evenly spaced windows of up to 480 content tokens
including first and last. Concatenate first, normalized average, and last window
vectors, then normalize. No encoder fine-tuning or runtime network access.
Content cache keys include full text, revision, and preprocessing settings.

## Running and resuming

```bash
.venv-modeling/bin/python scripts/run_rasch_study.py --stage diagnostics --predictions
.venv-modeling/bin/python scripts/run_rasch_study.py --stage measurements --resume
.venv-modeling/bin/python scripts/run_rasch_study.py --stage tune --resume
.venv-modeling/bin/python scripts/run_rasch_study.py --stage adapt --resume
.venv-modeling/bin/python scripts/run_rasch_study.py --stage semantic --resume
```

If the semantic gate triggers and the encoder is not prepared:

```bash
UV_PROJECT_ENVIRONMENT=.venv-modeling uv sync --extra semantic
.venv-modeling/bin/python scripts/run_rasch_study.py --prepare-encoder
.venv-modeling/bin/python scripts/run_rasch_study.py --stage semantic --resume
```

`--stage all` runs the entire procedure. `--predictions` additionally exports
distinct-input probabilities, raw/calibrated logits, and outcome sufficient
statistics without raw item text. Cached candidate scores remain compact.
Source/config/data mismatches refuse resume; adding the prepared encoder is the
one explicitly permitted configuration extension, preserving lexical caches.

Outputs are isolated under `artifacts/results/rasch-v2/`. The final artifact is
selected using cross-validation over all public categorical domains and then
fitted on its selected public-data scope. Its selection score is not an outer
performance estimate. Refit grouped removals of each outer-selected model are
diagnostic comparisons, not a second selection using outer labels.

## Promotion criteria

Compare the full nested procedure with the unchanged Beta control (previous ALC
0.204758). B0 below 0.25 and B31 below 0.170219 are useful secondary targets, not
requirements to declare an experiment complete. Report every benchmark and
budget; distinguish consistent transfer from gains driven by Multi-SWE-Bench's
82 of 140 pairs. Keep Beta recommended if the procedure fails to improve.

## Completion checks

After all stages and the final public-data fit complete:

```bash
.venv-modeling/bin/python -m pytest
.venv-modeling/bin/python scripts/check_rasch_study.py --require-complete
.venv-modeling/bin/python scripts/verify_rasch_runtime.py
.venv-modeling/bin/python scripts/report_rasch_study.py
```

The artifact audit verifies the complete predeclared grids, all five nested
selection procedures, calibration training partitions, converged cached fits,
source/artifact hashes, and Brier recomputed from every selected-model exported
prediction. It also ties outer exports to their saved inner selections, requires
every selected feature group's matched removal and separate converged fit, and
checks the final serialized model against its all-public-data selection.
The runtime audit reconstructs public-data acquisition prefixes and
compares batch and public `[subject, item]` calls with saved predictions at
budgets 0, 1, and 31, including long items and unknown-subject handling.

The report uses matched pair/seed differences for group removals. It also reports
matched MAP-versus-posterior inner-validation scores with backbone, calibration,
and prior held fixed (`matched_adaptation_comparisons.csv`), so changes in the
selected backbone cannot be mistaken for the effect of posterior averaging.
These comparisons are diagnostic and never modify the predeclared selection.
The report includes
benchmark-balanced and leave-one-benchmark-out improvement over Beta. Its
stratified pair bootstrap averages seeds within pairs and describes uncertainty
within the observed domains, not confidence about a new private benchmark.
