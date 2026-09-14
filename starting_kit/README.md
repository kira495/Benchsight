# Starting Kit — Predictive AI Evaluation Competition

Your submission is a zip containing a `model.py` at its root that defines:

```python
def predict(input: list, labeled: list | None = None) -> float
```
- `predict()` is called once per distinct `[subject, item]` input; it must accept the input pair as its first argument, plus the labeled list as its second, and return the predicted probability (in [0, 1]) that the subject answers the item correctly. The platform reuses that probability for repeated outcomes with identical inputs.
- `input` is a Python `list` of exactly two `dict`s — `[subject, item]` — and every value is a plain `str` (blank fields are the empty string `""`):
  - `subject` describes the AI system being evaluated, with exactly these keys: `normalized_name`, `provider`, `release_date`, `access_date`, `harness`, `reasoning_effort`, `harness_version`, `subject_features_extra`.
  - `item` describes the task, with exactly these keys: `item_content` (the task text), `item_features` (task metadata), `interactors` (other agents/tools involved in the evaluation).
- `labeled` is a `list` of `[[subject, item], label]` entries: each holds a pair shaped exactly like `input`, plus an integer `label` (1 = the subject answered that item correctly, 0 = incorrectly). It is an empty list when no labels were revealed — never rely on it being non-empty.
- The return value must be a single `float` in [0, 1] (anything `float()` can convert is accepted; `NaN`, infinities, or out-of-range values fail the submission). Example `input`: 

```python
[
  { # subject
    "normalized_name":        "CalculatorNet-3000",
    "provider":               "Abacus Inc.",
    "release_date":           "2026-01-01",
    "access_date":            "2026-02-01",
    "harness":                "claude_code",
    "reasoning_effort":       "low",
    "harness_version":        "1.2.3",
    "subject_features_extra": "",
  },
  { # item
    "item_content":  "What is 1 + 1?",
    "item_features": "tier=easy;points=1",
    "interactors":   "",
  },
]
```

- We defined a "subject" as a combination of base model together with its evaluation settings (provider, harness setting, reasoning effort, ...). The same base model run under different settings is a different subject. 


- The same item may have multiple independent outcomes for a subject. All those outcomes contribute to scoring, using the same predicted probability. The platform selects complete `(benchmark, subject)` groups under a limit of 1,000 distinct predictions, with preference for benchmarks and subjects represented less often in the draw and random tie-breaking. Each chosen group includes all its available items and outcomes; groups that exceed the remaining budget are skipped. The run may use fewer than 1,000 calls when no further complete group fits. There is no fixed subject count per benchmark. Subjects are chosen by the platform and are not announced in advance. See `sample_code_submission/model.py` for the full interface documentation. (Naming note: in the runtime CSV files the subject identifier column is called `model_id` for historical reasons — it carries opaque subject aliases like `subject_017`, which are stable across submissions so you can recognize a subject you have seen before.)

Optional files, all at the zip root:

- `labeling.py` — defines `acquisition_function(input) -> float` for adaptive labeling: it scores every test pair, and the true labels of the top-scoring pairs are revealed to `predict()` via `labeled` (fixed server-side budget of 5 per subject; without the file, or if it crashes, random labels are revealed instead — never fatal).
- `models.txt` — public HuggingFace repos your code loads, one per line, maximum 5. Required if you load any HF model: repos are pre-downloaded before your code runs and the hub is offline at runtime, so undeclared models fail to load.
- `requirements.txt` — extra pip packages (pre-built wheels only) on top of the preinstalled pinned stack (torch, transformers, scikit-learn, ...).
- `prediction_config.json` — optionally reduce prediction concurrency, for example `{"concurrency": 1}` for sequential execution. Integers from 1 to 16 are accepted; the platform caps the value at its configured limit. API-based submissions normally use up to 16 workers, ordinary CPU submissions use up to four, and GPU submissions use one. Unrecognized API clients or submissions that also load local models may receive the lower limit. The actual worker count is recorded in `labeling_log.json`.

Runtime notes: 
- Network access is restricted to an allowlist (no general internet, which means you cannot fetch data or code at runtime).
- The whole run must finish within 8 hours, so per-call cost of `predict()` matters.
- Heavy training should happen offline before submitting (e.g. publish a trained model to HuggingFace and load it at module init).
- API-based submissions use up to 16 isolated prediction processes by default; ordinary CPU submissions use up to four. Every call still receives one `[subject, item]` pair and returns one probability; no batch function or participant-managed concurrency is required. GPU submissions use one process. Workers share the submission's existing resource allocation and finish within the same eight-hour deadline.
- Each prediction worker imports `model.py` once and keeps its own module state and caches. The parent also imports the model for validation and optional labeling. Predictions must not rely on earlier calls or on state modified by `acquisition_function()`; every call receives its own copy of the same revealed examples through `labeled`. Use `{"concurrency": 1}` for stateful predictors, large CPU models that cannot fit multiple copies in memory, or API accounts needing lower request rates. Identical inputs reuse a prediction in both sequential and concurrent execution. Concurrency increases the rate of API requests; it does not provide a per-token discount. One `predict()` call may itself make multiple API requests.
- `labeling_log.json` distinguishes actual `prediction_calls_count`, reused rows in `prediction_reuse_count`, and all scored response rows in `predictions_count`.
- Use unique names for files your predictor writes. Processes have separate temporary directories (`TMPDIR`) and a `PAIEC_PREDICTION_WORKER_ID`, but the submission directory is shared. The platform restores result order, reports progress during prediction, and stops outstanding workers if any prediction fails or exceeds its deadline.

## What's in the kit

- `sample_code_submission/` — a minimal working submission: `model.py` (constant-probability baseline) plus an optional `labeling.py` showing the adaptive-labeling hook (`acquisition_function`), which lets your submission request a few ground-truth labels mid-run.
- `templates/` — starting points for common setups:
  - `hf_submission/` — load one HuggingFace model (declared in `models.txt`).
  - `multi_hf_submission/` — load several HuggingFace models.
  - `labeling_addon/` — drop-in `labeling.py` for adaptive labeling.
- `tools/` — run these before submitting:
  - `python tools/check_submission_zip.py your_submission.zip` — validates the zip layout, `models.txt`, and HuggingFace references.
  - `python tools/run_smoke_test.py your_submission_dir/` — runs your `predict()` (and `labeling.py` if present) against the sample data.
  - `python tools/run_smoke_test.py your_submission_dir/ --concurrency 4` — exercises the same isolated worker pool used for CPU/API submissions. The optional `prediction_config.json` can reduce this concurrency too.
- `sample_data/` — tiny CSVs in the exact format the ingestion program reads at runtime (`test/test_items.csv`, `test/test_pairs.csv`, `test/models.csv`) plus example ground truth (`ref/ground_truth.csv`). The ingestion program joins these into the `[subject, item]` pairs your `predict()` receives; `run_smoke_test.py` builds the same pairs locally.

## Scoring

Results appear in the **Detailed Results** panel for your submission. The table has one row for each evaluated subject and benchmark, identified by anonymous IDs such as `subject_017` and `benchmark_003`. Both IDs stay the same across submissions and evaluation snapshot updates; adding or removing subjects or benchmarks does not renumber existing IDs. Only evaluated combinations appear in the table, and benchmark names are not shown. There is no public leaderboard.

- **Brier score:** mean squared error between the predicted probability and the 0/1 outcome. Lower is better; 0 is perfect and a constant prediction of 0.5 scores 0.25. This remains the primary score.
- **Calibration ECE:** count-weighted mean absolute difference between mean predicted probability and observed positive rate in ten fixed bins: [0, 0.1), …, [0.9, 1]. Lower is better. It depends on binning and sample counts and is a diagnostic, not a replacement for Brier score.
- **Number of Items:** the number of evaluated item responses; repeated runs of the same item count separately.

For a fixed evaluation snapshot and subject–benchmark combination, all stored response rows are included whenever that combination is selected. This removes within-benchmark item resampling. Scores can still change with labeling examples or predictor randomness, and coverage can change as benchmarks and subjects are selected. Compare matching subject–benchmark IDs within the same snapshot. Older evaluations without anonymous benchmark IDs show a subject-only table, pooling each subject's evaluated pairs across benchmarks.
