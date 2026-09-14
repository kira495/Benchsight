# Predictive AI Evaluation Competition — Project Reference

> **Competition:** The Predictive AI Evaluation Competition at NeurIPS 2026  
> **Organizer:** Stanford AI Measurement Science (AIMS)  
> **Official page:** <https://aimslab.stanford.edu/competition>  
> **Submission platform:** <https://www.codabench.org/competitions/17828/>  
> **Public training data:** <https://huggingface.co/datasets/aims-foundations/measurement-db>  
> **Organizer contact:** `aimslab@cs.stanford.edu`  
> **Submission deadline:** **20 November 2026, 23:59 Anywhere on Earth (AoE)**  
> **Status:** **FROZEN reference snapshot**  
> **Frozen:** 15 September 2026  
> **Official competition page verified:** 14 September 2026  
> **Supplied starter kit and dataset snapshot verified:** 15 September 2026

This file is the project's frozen competition brief. Future agents should read it before designing models, preparing data, or packaging a submission, but should not modify it during routine project work. Reopen it only when the user explicitly requests a revision or when an organizer communication, replacement starter kit, or changed official rule materially invalidates it. The official competition page, organizer communications, Codabench configuration, and the current starter kit take precedence if they conflict with this document. Recheck time-sensitive operational details once before the final submission.

## 1. What the challenge is

The task is to predict whether a particular AI system will answer a previously unseen evaluation item correctly **without running that system on that item**.

For each target, the submitted code receives:

1. attributes describing an AI **subject** (a fixed model/evaluation configuration),
2. attributes describing an evaluation **item**, and
3. optionally, up to five revealed item outcomes for that subject through the test-time adaptation mechanism.

The code must return a calibrated probability that the target response is correct:

\[
\hat p = P(Y=1 \mid \text{subject attributes, item attributes, revealed labels})
\]

This is a **benchmark-level cold-start** problem. Candidate benchmarks are assigned to either a public training pool or a private test pool before item-level curation. The held-out test items come from benchmarks in the private test pool, whose outcomes have not appeared in the public training release.

Participants do not choose the subjects on which a submission is scored. Attempts to select, identify, or target private test subjects or benchmarks are prohibited.

## 2. Core vocabulary

- **Subject:** One fixed configuration of model, evaluation harness/scaffold, harness version, and reasoning effort. The same base model under two harnesses counts as two subjects.
- **Item:** One question or task, together with item features and any tools or agents involved in the interaction.
- **Response:** One recorded run of one subject on one item, labeled `1` for correct and `0` for incorrect.
- **Target:** One response that the submission must predict. Repeated attempts are distinct targets; if a subject attempted one item three times, that produces three targets.
- **Training pool:** Pre-assigned benchmarks whose verified item-level response data may be released publicly and used for competition-specific training.
- **Test pool:** Pre-assigned benchmarks curated privately by the organizers and used for cold-start evaluation.
- **Formative subset:** Private data used for per-submission feedback during development.
- **Summative subset:** Separate private data used for final evaluation; it is common to all teams and is not used for iterative feedback.

## 3. Registration and team rules

- Anyone may participate, regardless of affiliation. There is no participation fee.
- Registration is by email to `aimslab@cs.stanford.edu` and requires organizer approval before submitting.
- The registration email must give the team name and, for every member:
  - name,
  - affiliation,
  - email address,
  - Codabench account, and
  - Hugging Face account.
- A team may have at most **six** members.
- Each participant may belong to only **one** team.
- Cross-institutional teams are encouraged.
- Organizers and their immediate collaborators may submit entries for comparison.

## 4. Submission format

Submit a ZIP archive to Codabench. Files must be at the **archive root**, not inside an extra enclosing directory.

```text
submission.zip/
├── model.py              # required: defines predict()
├── labeling.py           # optional: defines acquisition_function()
├── models.txt            # optional: Hugging Face repositories to prefetch
├── requirements.txt      # optional; installation is organizer-policy gated
├── prediction_config.json # optional: reduce prediction-worker concurrency
└── any_other_files/      # optional fitted state, artifacts, templates, etc.
```

Create the archive from inside the submission directory:

```bash
cd my_submission
zip -r ../my_submission.zip .
```

Validate it with the starter kit before uploading:

```bash
python tools/check_submission_zip.py my_submission.zip
python tools/run_smoke_test.py my_submission/
```

Teams may upload multiple submissions. By the deadline, the team must **email the organizers to identify its final submission**. The selected final submission is scored automatically and graded manually.

### Required API: `model.py`

```python
def predict(input: list[dict], labeled: list | None = None) -> float:
    """Return P(correct) for one target."""
    subject, item = input
    ...
```

The platform calls `predict(input, labeled=...)` once per **distinct** `[subject, item]` input. If there are repeated outcomes with an identical input, the returned probability is reused for every outcome; every outcome still contributes separately to scoring. The function must accept `labeled` as a keyword argument.

`input` is exactly `[subject, item]`.

The `subject` dictionary has exactly these eight fields:

| Field | Meaning |
|---|---|
| `normalized_name` | Canonical AI-system name |
| `provider` | Organization that released the model |
| `release_date` | Model release date |
| `access_date` | Date on which the response was recorded |
| `harness` | Agent scaffold or CLI driving the model |
| `harness_version` | Harness version |
| `reasoning_effort` | Reasoning-effort setting |
| `subject_features_extra` | Other recorded run settings |

The `item` dictionary has exactly these three fields:

| Field | Meaning |
|---|---|
| `item_content` | Task text presented to the subject |
| `item_features` | Other item attributes |
| `interactors` | Tools or agents involved in the interaction |

All runtime values are plain strings. The starter kit resolves an inconsistency on the competition webpage: blank or missing fields are normalized to the empty string `""`, not `None`.

`predict()` must return:

- a native Python `float`,
- finite (not `NaN` or infinity), and
- in the closed interval `[0, 1]`.

NumPy/PyTorch scalar values must be converted with `float()`. Exceptions, strings, tensors, non-finite numbers, or out-of-range values fail evaluation.

A valid constant baseline is:

```python
def predict(input: list[dict], labeled: list) -> float:
    return 0.5
```

It obtains a Brier score of `0.25` everywhere.

### Optional API: `labeling.py`

```python
def acquisition_function(input: list[dict]) -> float:
    """Score how useful it would be to reveal this candidate label."""
    ...
```

The test-time adaptation mechanism works as follows:

1. The platform exposes subject/item attributes for candidate pairs.
2. If `labeling.py` is present, it evaluates `acquisition_function(input)` for every candidate pair before prediction and reveals the true labels of the **five highest-scoring pairs per subject**.
3. If `labeling.py` is absent, the platform instead reveals **five random labels per subject**.
4. Revealed observations are passed into `predict()` as `labeled` entries of the form `[[subject, item], label]`.
5. `label` is binary: `1` means correct and `0` means incorrect.
6. At runtime `labeled` is empty when no labels are revealed. For compatibility with the documented signature and sample code, `predict()` should also tolerate `None`.
7. The acquisition score must be a finite numeric value. It is a ranking score and has no documented probability/range constraint; higher means more desirable.
8. If `labeling.py` is missing, crashes, times out, or returns a non-finite value, the run falls back to random label selection. An acquisition failure is not fatal to the submission.

The optional acquisition strategy is itself evaluated indirectly by how useful its five chosen labels are for predicting the remaining responses.

## 5. Runtime and dependency constraints

- Only **Python** submissions are supported.
- There is no runtime training hook. Train offline and load fitted state during module import.
- Each run has an **8-hour total wall-clock limit**, including module setup.
- Network access during scoring is limited to approved hosted inference APIs.
- Internet-enabled tools such as web search and browsing are prohibited during scoring.
- Teams using a supported hosted API (the FAQ names Claude, Gemini, and GPT) must provide their own provider API keys.
- Local models must either be bundled in the ZIP or declared in `models.txt` for prefetching outside the sandbox.
- Models cannot be downloaded at runtime.
- `requirements.txt` is accepted, but runtime installation is organizer-controlled and disabled by default.
- Hugging Face `trust_remote_code` is disabled by default; do not depend on it.
- The platform may use isolated prediction processes: normally up to 16 for API submissions, up to 4 for ordinary CPU submissions, and 1 for GPU submissions. Unrecognized API clients or API submissions that also load local models may receive the lower limit.
- Every worker imports `model.py` once and has its own module state/cache. The parent process also imports it for validation and optional labeling.
- Predictions must not depend on prior `predict()` calls or state mutated by `acquisition_function()`; each call receives its own copy of the revealed examples.
- Identical inputs reuse one prediction in both sequential and concurrent execution.
- All workers share the same resource allocation and eight-hour deadline. Concurrency raises API request rate and duplicates in-memory model state; it does not reduce token costs.
- If submission code writes files, use unique names. Workers have separate `TMPDIR` values and a `PAIEC_PREDICTION_WORKER_ID`, but the submission directory itself is shared.

To reduce concurrency, place this exact object in `prediction_config.json`:

```json
{"concurrency": 1}
```

The only accepted key is `concurrency`; its value must be an integer from 1 through 16. This can reduce the platform limit but cannot increase it. Sequential execution is appropriate for stateful predictors, large CPU models that cannot fit in several processes, or API accounts with low rate limits.

Documented local-model allocation:

| Largest declared model | Allocation |
|---|---|
| Up to 70B parameters | 1 × B200 |
| Up to 140B parameters | 2 × B200 |
| Up to 300B parameters | 4 × B200 |

Additional `models.txt` limits:

- maximum **5** repositories,
- maximum **1,000 GB** per repository,
- maximum **1,024 GB** combined, and
- any single repository above **300B parameters** is rejected.

The starter-kit validator further requires each non-comment line of `models.txt` to be a plain Hugging Face repository ID, not a URL, token, path, or command. Entries must be unique. Any Hugging Face repository referenced by `from_pretrained()` or `SentenceTransformer()` must appear in the root-level `models.txt` unless it points to files bundled locally.

`requirements.txt` must also be at ZIP root and may contain named pip packages only. Pip option lines, URLs, local paths, and nested requirements files are rejected; packages must be available as pre-built wheels under organizer policy.

These allocations and API/dependency policies are operational details that should be rechecked in the current starter kit and Codabench immediately before packaging.

## 6. Data and permitted training sources

The public Measurement Data Bank is the main competition training resource. It contains standardized item-level AI evaluation data and may grow during the competition as more benchmarks are verified.

Important split rules:

- Candidate benchmarks are randomly assigned to separate training and test pools **before** item-level curation begins.
- The assignment and sampling design remain fixed even as curated collections grow.
- Verified training-pool data are released to all participants.
- Test-pool benchmarks are curated separately by organizers and remain private.
- **Any additional item-level data curated or used for competition-specific training must come from benchmark names in the pre-specified public training pool.**
- All training sources must be disclosed in the technical report.
- Pretrained models are allowed, but must be disclosed and packaged/prefetched in an approved way.

The Hugging Face dataset is gated: it is publicly listed, but a user must log in, accept its conditions, and share requested contact information before accessing the files. AIMS licenses its original curation/organization/metadata under **CC BY-SA 4.0**; third-party benchmark materials retain their own upstream licenses and terms.

Do not assume that any publicly available benchmark may be added to the competition training set. Check its public-pool assignment and curation status first.

## 7. Evaluation and feedback

### Brier score

Predictive performance is evaluated with the Brier score:

\[
\operatorname{Brier} = \frac{1}{n}\sum_{i=1}^{n}(p_i-y_i)^2
\]

where `p_i` is the predicted probability and `y_i ∈ {0,1}` is the observed outcome.

- **Lower is better.**
- `0` is perfect.
- A constant prediction of `0.5` scores `0.25`.
- The score rewards honest, calibrated probabilities; unjustified extreme probabilities are costly.

The platform computes Brier scores separately for every represented **subject × benchmark** combination. During the submission period, feedback appears in Codabench's private **Detailed Results** panel:

- rows: stable numeric subject aliases such as `subject_001`,
- columns: benchmark IDs,
- cells: mean Brier score for sampled responses in that subject/benchmark pair.

There is no public leaderboard. Two additional fields are diagnostic rather than replacements for the primary Brier score:

- **Calibration ECE:** count-weighted mean absolute gap between mean probability and observed positive rate in ten fixed bins: `[0, 0.1)`, ..., `[0.9, 1]`. Lower is better.
- **Number of Items:** number of scored response rows; repeated outcomes for one item count separately.

### Formative evaluation

- Each formative submission selects complete **benchmark × subject groups** under a budget of up to **1,000 distinct predictions**. Selection prefers benchmarks and subjects represented less often, with random tie-breaking.
- Every selected group includes all its available items and outcomes. A group that exceeds the remaining budget is skipped, so a run may make fewer than 1,000 distinct prediction calls. There is no fixed number of subjects per benchmark.
- Whenever a group is selected, all stored response rows for that group in the evaluation snapshot are scored; there is no within-group item resampling. Repeated identical inputs share a prediction but every outcome is scored.
- The draw is seeded by the submission identifier and is reproducible for that archived submission.
- Different submissions receive different draws.
- Subjects are visited in a random per-submission order.
- Teams cannot select which subjects are evaluated.
- A numeric subject alias denotes the same subject across submissions, allowing evidence about that alias to accumulate.
- Anonymous benchmark IDs are also stable across submissions and evaluation-snapshot updates; adding/removing subjects or benchmarks does not renumber existing aliases.
- Only the submitting team sees its formative matrix until the competition event.

Compare matching subject × benchmark IDs within the same evaluation snapshot. Scores may still change because the revealed labels or predictor randomness change, and coverage may change as different groups are selected. Older evaluations without anonymous benchmark IDs may show subject-only tables pooled across benchmarks.

The organizers state that fresh draws are designed so repeated uploads cannot be used to reconstruct hidden labels or subject identities. Attempting to do so is prohibited regardless of whether a technique appears technically possible.

### Summative evaluation

- The summative subset is separate from formative feedback.
- Every team is evaluated on the same summative subset.
- It is withheld from iterative feedback and used in the final evaluation.

## 8. What determines finalists and awards

There is **not a published single-score rule that alone determines the winner**.

Five finalist teams will be invited to present at the competition event. Published finalist-selection criteria include, but are not limited to:

1. predictive performance on the common summative set,
2. scientific rigor of the method and experiments,
3. contributions to data curation and the competition community, and
4. clarity of the technical report.

For award consideration, a submission must be **fully reproducible**. Teams must:

- disclose all training data,
- disclose algorithmic details, and
- submit a technical report documenting the complete system design and experiments.

Technical reports will be submitted through OpenReview; the competition page says the portal will be announced. Therefore, optimizing Brier score is necessary for competitive predictive performance but is not by itself sufficient for finalist selection or awards.

The supplied Data Bank curation guide also mentions a **Data Curator Award**. Curators whose contributions meet program requirements may be eligible. It also says co-authorship on resulting papers depends on the quality, difficulty, and substantive nature of reviewed and merged curations plus contribution to the paper; curation count alone does not determine authorship.

## 9. Conduct, disclosure, and reproducibility rules

Prohibited during the competition:

- sharing code between teams,
- sharing predictions between teams,
- sharing held-out probes between teams,
- attempting to identify or target benchmarks assigned to the private test pool,
- attempting to recover hidden labels,
- attempting to recover hidden subject identities,
- attempting to choose or select the test subjects,
- using web search, browsing, or other unapproved internet-enabled tools during scoring.

Required or expected disclosure:

- all training sources,
- all algorithmic details needed for reproduction,
- pretrained models and other external model dependencies,
- complete system design and experiments in the technical report, and
- use of LLM-based coding assistants during development (per the organizers' request).

LLM coding assistants are permitted during development. The team remains fully responsible for submitted code, data, and scientific claims.

## 10. Failure codes

Hosted runs do not expose raw stdout/stderr. Codabench reports these documented codes:

| Code | Meaning |
|---:|---|
| `10`, `11` | unusable `model.py` |
| `12` | unusable `labeling.py` |
| `40` | exception inside `predict()` |
| `41` | per-call timeout |
| `42` | invalid return value |
| `50` | total time limit exceeded |

Use the starter kit's local validator and smoke test for detailed debugging before upload.

## 11. Benchmark inventory and curation

This section distinguishes two related processes:

1. **Inventory construction:** how AIMS identified candidate benchmark papers.
2. **Item-level curation:** how contributors turn eligible benchmarks and their result records into verified Measurement Data Bank entries.

### 11.1 Inventory construction procedure

According to the supplied “Benchmark Inventory Curation Procedure”:

1. A Python program retrieved the complete paper set for selected conferences from OpenReview (for example, NeurIPS 2025).
2. For each paper, it downloaded the official PDF and recorded the OpenReview ID, submission number, title, authors, acceptance decision, presentation type, venue, PDF path, dataset URL, code URL, and Croissant metadata when available.
3. Papers were deduplicated by OpenReview ID. Titles and benchmark-related keywords were **not** used to pre-filter papers.
4. `pypdf` extracted plain text from the first three physical pages, with physical-page markers. Null characters and irrelevant accessibility data were removed. Complete PDFs and page images were not sent to the classifier.
5. Claude Haiku 4.5 received the extracted text, selected metadata, and a predefined classification prompt.
6. A qualifying new benchmark had to be an explicit and substantive contribution that introduced a materially new, reusable evaluation task, dataset, test set, suite, challenge, testbed, generator, or protocol. It also had to specify both:
   - **what** was evaluated (the evaluation artifact), and
   - **how** it was evaluated or scored (the evaluation protocol).
7. Merely evaluating a new method on established benchmarks did not qualify. A training dataset, model, metric, leaderboard result, or small diagnostic set for a single experiment did not qualify by itself. An extension qualified only if it created a substantive, independently reusable evaluation artifact or protocol.
8. Each paper was classified as one of:
   - proposes a new benchmark,
   - analyzes existing benchmarks,
   - other benchmark-focused work,
   - unrelated to benchmark development, or
   - requires review.
9. The model returned structured JSON with the primary class, new benchmark names, confidence, justification, and page-numbered evidence. Evidence contained the physical PDF page, section, criterion, exact excerpt, and interpretation. A positive decision required evidence for both artifact and protocol.
10. The program preserved source metadata and added `is_benchmark_paper`, `is_proposing_new_benchmark`, `is_meta_benchmark`, `annotation_status`, and `annotation`. The three indicator fields were derived programmatically from the primary class rather than independently generated by the model.

This procedure explains the provenance of the candidate inventory. It is not itself a model-submission requirement.

### 11.2 Item-level curation rules relevant to competitors

- Check the candidate benchmark's curation status in the public inventory before starting.
- Contact the organizers to coordinate the contribution.
- For competition-specific curation, stay within benchmark names assigned to the public training pool.
- Eligible **base models** for competition curation are currently restricted to releases from **2025–2026**. This restriction does not apply to general Data Bank contributions.
- Reasonable additions to the competition's eligible model list may be proposed to organizers with a short rationale, but require organizer confirmation.
- Follow the Measurement Data Bank schema and step-by-step curation instructions.
- Human supervision is required for integrity even when AI agents assist.
- Verify:
  1. correctness of the characteristic test,
  2. that the curated table matches the characteristic test, and
  3. two independent peer reviews.
- Seek one review from a benchmark author. If no author responds within **7 calendar days** of a documented review request, record the contact attempt and obtain a second qualified community or maintainer review.
- Both reviewers must be independent of the curation.
- AI may be used as a coding assistant, but the human contributor is responsible for final data quality.

Useful curation sources:

- Candidate inventory: <https://docs.google.com/spreadsheets/d/1T69QyIZJRWX3d-Tmuh_lcFwtpqv9ytcLxfLWKn6gopI/edit>
- Curation instructions/data schema: linked from the official competition page and inventory tabs
- Measurement DB GitHub: <https://github.com/aims-foundations/measurement-db>
- Measurement DB Hugging Face: <https://huggingface.co/datasets/aims-foundations/measurement-db>

## 12. Baseline described by the organizers

The published baseline is conceptual rather than a fully specified recipe. It:

- combines subject and item descriptions with any labels revealed for that subject,
- retrieves related evidence from a bundled offline corpus,
- iteratively revises a probability estimate for at most ten retrieval steps,
- returns a revealed outcome directly if the exact target is among the labels,
- clips non-revealed probabilities away from exact 0 and 1,
- caches predictions by subject/item pair,
- precomputes uncached pairs with a worker pool,
- shortens retrieval when near the time budget, and
- falls back to the subject's revealed-label base rate.

Its optional acquisition heuristic favors representative, typical-length items. The organizers do **not** specify its retrieval prompts/tools in full, belief initialization/update rules, stopping threshold, acquisition formula, or clipping epsilon. Treat it as design inspiration, not as a reproducible official benchmark to beat.

## 13. Project implementation checklist

Before modeling:

- [x] Obtain and preserve the current starter kit. The supplied archive is `starting_kit.zip` with SHA-256 `ab5086ac7f3cdc4003b3be8e14609d68e9065497176ae5e93e095ac7ea1b609e`; it is extracted in `starting_kit/`.
- [x] Obtain the gated public training release. Local snapshot: `data/measurement-db/`; pinned revision: `2338e6afea4dd6336e42b7b7bf3f7858398f4e15`; downloaded 15 September 2026. The revision is also recorded in `data/measurement-db.REVISION`.
- [ ] Record all external and derived training sources for later disclosure.
- [x] Inspect the starter-kit runtime schema, identifier behavior, missing-value representation, and repeat handling.
- [ ] Inspect those properties in the full training release and reconcile them with the runtime schema.
- [ ] Confirm team registration and Codabench access.

During development:

- [ ] Establish constant and simple statistical baselines before complex models.
- [ ] Validate probabilities globally and per subject × benchmark cell.
- [ ] Evaluate calibration as well as discrimination because the metric is Brier score.
- [ ] Simulate benchmark-level cold start; do not leak items from the same held-out benchmark across train/validation.
- [ ] Evaluate both no-label (`labeled == []` or compatibility `None`) and five-label adaptation paths.
- [ ] Compare a learned acquisition function against the platform's five-random-label fallback.
- [ ] Handle empty strings, compatibility `None`, unseen categories, malformed free-form feature strings, and very long item text safely.
- [ ] Ensure deterministic, bounded runtime and a robust fallback prediction.
- [ ] Track every data, model, prompt, and software dependency for reproducibility.

Before submission:

- [ ] Put `model.py` and optional `labeling.py` at ZIP root.
- [ ] Load fitted state at import; do not expect a training callback.
- [ ] Guarantee every call returns a finite numeric value convertible to a native `float` in `[0, 1]`; explicitly return `float(...)` for portability.
- [ ] Test empty and populated `labeled` inputs.
- [ ] Test offline/no-network execution unless using an explicitly approved API.
- [ ] Run `check_submission_zip.py` and `run_smoke_test.py` from the current starter kit.
- [ ] Verify dependency/model packaging against current size, repository, and `trust_remote_code` rules.
- [ ] Upload to Codabench and inspect failure codes/private formative feedback.
- [ ] Email organizers before the deadline to designate the final submission.
- [ ] Prepare a reproducible technical report with all required disclosures.

## 14. Items still requiring organizer or platform confirmation

Do not invent answers to these. Resolve them from the current Codabench configuration or organizers:

- Formal starter-kit version identifier, container image, Python version, and pinned preinstalled dependency versions. The supplied ZIP contains no explicit version file.
- Exact per-call timeout corresponding to failure code `41`.
- Exact supported hosted inference APIs, credential injection mechanism, rate limits, and network allowlist.
- Server-side acquisition-score tie-breaking behavior.
- Exact aggregation, ranking, or tie-breaking rule across subject × benchmark Brier cells. The page defines cell scores but does not publish a single scalar finalist formula.
- Submission-count/rate limits, if any.
- The final technical-report template, page limit, OpenReview portal, and deadline.
- Competition-event date/location and prize details.
- Exact Data Curator Award thresholds and judging process.

## 15. Source and update policy

This reference consolidates:

1. the official AIMS competition page, checked 14 September 2026;
2. the official public Measurement Data Bank dataset card;
3. the user-supplied “Building an AI Measurement Data Bank” guide dated 5 September 2026;
4. the user-supplied AIMS competition-page capture; and
5. the user-supplied Benchmark Inventory Curation Procedure; and
6. the supplied starter kit, extracted locally at `starting_kit/` and inspected on 14 September 2026.

When new materials arrive, update this file and add a dated note below. Prefer sources in this order:

1. direct, current organizer communication,
2. current starter-kit code and validation fixtures,
3. current Codabench competition configuration,
4. current official AIMS competition page,
5. public dataset/curation documentation, then
6. this summary.

### Change log

- **2026-09-15:** Reference frozen. Routine updates are no longer expected; amendments require an explicit request or a material official rule change.
- **2026-09-15:** Downloaded and verified the gated Measurement Data Bank snapshot at commit `2338e6afea4dd6336e42b7b7bf3f7858398f4e15` (about 1.1 GB, 32 repository files) into `data/measurement-db/`.
- **2026-09-14:** Inspected and smoke-tested the supplied starter kit. Resolved missing values as empty strings; documented distinct-input prediction reuse, complete-group formative sampling, ECE diagnostics, worker isolation/concurrency, `prediction_config.json`, validation rules, and nonfatal adaptive-labeling fallback.
- **2026-09-14:** Initial consolidated reference created. Flagged the `null` versus empty-string inconsistency and all details that still require inspection of the starter kit.
