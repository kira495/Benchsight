# Predictive AI Evaluation Competition — Project Reference

> **Competition:** The Predictive AI Evaluation Competition at NeurIPS 2026  
> **Organizer:** Stanford AI Measurement Science (AIMS)  
> **Official page:** <https://aimslab.stanford.edu/competition>  
> **Submission platform:** <https://www.codabench.org/competitions/17828/>  
> **Public training data:** <https://huggingface.co/datasets/aims-foundations/measurement-db>  
> **Organizer contact:** `aimslab@cs.stanford.edu`  
> **Submission deadline:** **30 October 2026, 23:59 Anywhere on Earth (AoE)**
> **Competition session:** **11 December 2026, 08:00–10:15 Sydney time, in person**
> **Status:** **UPDATED live-rule reference**
> **Updated:** 17 September 2026
> **Official competition page verified:** 17 September 2026
> **Supplied starter kit and dataset snapshot verified:** 15 September 2026

This file is the project's current competition brief. Future agents should read it before designing models, preparing data, or packaging a submission. The official competition page, organizer communications, Codabench configuration, and the latest starter kit take precedence if they conflict with this document. The locally preserved starter kit predates the live test-time-adaptation interface described below and must not be treated as authoritative for that interface. Recheck time-sensitive operational details once before the final submission.

## 1. What the challenge is

The task is to predict whether a particular AI system will answer a previously unseen evaluation item correctly **without running that system on that item**.

For each target, the submitted code receives:

1. attributes describing an AI **subject** (a fixed model/evaluation configuration),
2. attributes describing an evaluation **item**, and
3. optionally, revealed outcomes from the same subject–benchmark pair under nested label budgets of `0`, `1`, `3`, `7`, `15`, and `31`.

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

The `item` dictionary has exactly these four fields:

| Field | Meaning |
|---|---|
| `item_content` | Task text presented to the subject |
| `item_features` | Other item attributes |
| `interactors` | Tools or agents involved in the interaction |
| `benchmark_id` | Stable anonymous benchmark identifier shared by target items and acquired examples from the same benchmark |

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
def acquisition_function(
    input: list[dict],
    prediction: float | None = None,
    labeled: list | None = None,
    context: dict | None = None,
) -> bool:
    """Return True to reveal this candidate outcome, or False to skip it."""
    ...
```

The test-time adaptation mechanism works as follows:

1. For each subject–benchmark pair with at least **80 distinct items**, items are split 50/50 into fixed acquisition and evaluation pools. All responses for an item remain together.
2. Acquisition items are never scored. Evaluation outcomes are never revealed.
3. Every submission is evaluated on the same evaluation items at budgets `0`, `1`, `3`, `7`, `15`, and `31` labels per pair.
4. One ordered acquisition trajectory supplies nested label sets: evidence available at a smaller budget remains available at larger budgets.
5. Acquisition candidates arrive one at a time in a fixed random order. The decision is irrevocable.
6. For each candidate the platform supplies its `input`, the current `prediction` computed from previously acquired evidence, `labeled`, and `context`.
7. Return `True` to reveal one recorded response or `False` to skip the candidate permanently. The outcome is hidden until a candidate is accepted.
8. If `labeling.py` is absent, the platform selects labels randomly. Error/fallback behavior should be verified against the replacement starter kit before relying on it.
9. Revealed observations are passed into `predict()` as `labeled` entries of the form `[[subject, item], label]`, where `label` is `1` for success and `0` otherwise.
10. At budget `0`, `labeled` is empty. `predict()` should also tolerate `None` defensively.

`context` contains the current pair's `subject_id`, `benchmark_id`, `labels_acquired`, `labels_remaining`, `max_labels` (31), and `items_remaining` (including the current candidate). `labels_remaining` means the unused allowance out of 31, not the distance to the next scoring budget.

The acquisition policy is evaluated indirectly through its effect on predictions at all six budgets. Optimize the ordered prefix, especially the early budgets, rather than only the final set of 31 labels.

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

### Brier score and Brier ALC

Predictive performance is evaluated with the Brier score:

\[
\operatorname{Brier} = \frac{1}{n}\sum_{i=1}^{n}(p_i-y_i)^2
\]

where `p_i` is the predicted probability and `y_i ∈ {0,1}` is the observed outcome.

- **Lower is better.**
- `0` is perfect.
- A constant prediction of `0.5` scores `0.25`.
- The score rewards honest, calibrated probabilities; unjustified extreme probabilities are costly.

The platform computes Brier scores separately for every represented **subject × benchmark** pair at each label budget. It then computes a normalized area under the learning curve on the log-budget axis:

\[
\operatorname{Brier\ ALC}
= 0.1B_0 + 0.2B_1 + 0.2B_3 + 0.2B_7 + 0.2B_{15} + 0.1B_{31}
\]

where `B_n` is the pair's Brier score with `n` acquired labels. The budgets map to equally spaced positions under `x = log2(n + 1)`; trapezoidal integration gives the endpoint weights `0.1` and the interior weights `0.2`.

Pair-level Brier ALC scores are averaged **equally across subject–benchmark pairs**, regardless of their response counts. Training and local validation should mirror this pair weighting rather than allowing large benchmarks to dominate.

During development, private formative feedback appears in Codabench under **Logs → Scoring output**:

- rows: stable numeric subject aliases such as `subject_001`,
- columns: benchmark IDs,
- cells/tables: Brier scores and ECE by budget plus pair-level Brier ALC summaries.

There is no public leaderboard. Two additional fields are diagnostic rather than replacements for the primary Brier score:

- **Calibration ECE:** count-weighted mean absolute gap between mean probability and observed positive rate in ten fixed bins: `[0, 0.1)`, ..., `[0.9, 1]`. Summary ECE uses the ALC budget weights. Lower is better, but ECE is diagnostic rather than the primary score.
- **Number of Unique Subject-Item Pairs:** fixed across budgets for the selected pair. Repeated outcomes share a prediction but all recorded responses contribute to Brier and ECE.

### Formative evaluation

- Each formative submission uses a newly sampled hidden-test subset capped at **1,000 unique subject–item pairs across the acquisition and evaluation pools**.
- All six label budgets within a submission use the same fixed evaluation responses.
- Acquisition/evaluation splits are fixed across submissions and budgets for eligible subject–benchmark pairs.
- Different submissions receive different draws.
- Teams cannot select which subjects are evaluated.
- Anonymous subject and benchmark IDs are randomly assigned once and permanent across submissions and evaluation snapshots. Matching IDs identify the same hidden subject or benchmark.
- Only the submitting team and organizers see formative feedback. Aggregate leaderboard visibility is announced separately.

Compare matching subject × benchmark IDs and budgets when diagnosing changes. Scores may still change because the hidden subset is resampled per submission, the acquired evidence changes, or the predictor/acquisition policy is stochastic.

The organizers state that fresh draws are designed so repeated uploads cannot be used to reconstruct hidden labels or subject identities. Attempting to do so is prohibited regardless of whether a technique appears technically possible.

### Summative evaluation

- The summative subset is separate from formative feedback.
- Every team is evaluated on the same summative subset.
- Automatic summative performance is Brier ALC, combined with manual review of the codebase and technical report.
- Organizers will review and rerun the released method to assess reproducibility, allowing expected variation from sampling, randomized algorithms, and API outputs.

## 8. What determines finalists and awards

There is **not a published single-score rule that alone determines the winner**.

The planned session includes five oral presentations totaling 60 minutes, followed by a 60-minute poster session. All teams may submit work for oral or poster consideration. Oral selection uses the final summative evaluation and considers:

1. predictive performance on the common summative set,
2. scientific rigor of the method and experiments,
3. contributions to data curation and the competition community, and
4. clarity of the technical report.

For presentation consideration, teams must submit the technical report and release the code used to develop and run the submission, plus any training data that differ from `measurement-db`. The report must link those materials and include rerun instructions. Teams must:

- disclose all training data,
- disclose algorithmic details, and
- submit a technical report documenting the complete system design and experiments.

Technical reports and links to released materials are due through the published OpenReview portal by the competition deadline. Therefore, optimizing Brier ALC is necessary for competitive predictive performance but is not by itself sufficient for oral selection.

The supplied Data Bank curation guide also mentions a **Data Curator Award**. Curators whose contributions meet program requirements may be eligible. It also says co-authorship on resulting papers depends on the quality, difficulty, and substantive nature of reviewed and merged curations plus contribution to the paper; curation count alone does not determine authorship.

## 9. Conduct, disclosure, and reproducibility rules

Prohibited during the competition:

- attempting to identify or target benchmarks assigned to the private test pool,
- attempting to recover hidden labels,
- attempting to recover hidden subject identities,
- attempting to choose or select the test subjects,
- extracting or sharing private test data or private formative feedback,
- using web search, browsing, or other unapproved internet-enabled tools during scoring.

The current conduct policy **encourages discussion of methods and sharing of code and permitted training data across teams**, provided shared contributions are acknowledged in the technical report. This replaces the earlier blanket code-sharing prohibition.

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

## 12. Public organizer baselines and Discord-backed strategy

The official [`paiec_baseline`](https://github.com/aims-foundations/paiec_baseline) repository currently provides three reference families:

- **Empirical mean:** predicts `0.5` at budget 0 and then uses the acquired outcome mean for the matching subject–benchmark pair.
- **Bayesian Linguistic Evaluator (BLE):** an LLM retrieves public evidence, revises a probability, and uses an uncertainty-oriented acquisition rule.
- **Empirical mean + BLE acquisition:** BLE selects labels while evaluation predictions use the pair-level empirical mean.

The repository warns that uncertainty sampling may produce an unrepresentative acquired sample. Reproduce these implementations from the current baseline repository instead of the older conceptual description previously recorded here.

The native Discord review (preserved in a local, non-published evidence archive) adds several technically relevant—but not competition-submission—signals:

- constrained joint maximum likelihood (CJMLE) may suit wide response matrices with few subjects and many items;
- CAIMIRA-style multidimensional IRT bridges Rasch/2PL and content-aware logistic factor models;
- an LLM-judge ensemble for pairwise item difficulty exhibited correlated errors and lower-than-expected majority accuracy;
- organizer Sang Truong emphasized conditioning item difficulty on the test-taker population and suggested calibrated Rasch ranks/difficulties as anchors; and
- a separate evaluation audit reported keyword leakage, embedding/stance confounding, and low agreement among independent LLM judges.

The strongest project hypothesis is therefore:

1. a constrained hierarchical response model with pair-equal training weights;
2. CAIMIRA-style content-aware item difficulty/relevance plus subject metadata;
3. leave-one-benchmark-out calibration and ablations;
4. a regularized per-pair posterior logit offset as labels arrive; and
5. a selection-aware, prefix-optimized acquisition policy tuned directly for Brier ALC at `0/1/3/7/15/31`.

Use LLM/BLE estimates as an optional calibrated ensemble feature, not as ground truth or the sole forecaster.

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
- [ ] Validate probabilities globally, by budget, and per subject × benchmark pair.
- [ ] Evaluate calibration as well as discrimination because the primary metric is pair-equal Brier ALC.
- [ ] Simulate benchmark-level cold start; do not leak items from the same held-out benchmark across train/validation.
- [ ] Evaluate the exact nested budgets `0/1/3/7/15/31` on the same held-out evaluation items.
- [ ] Compare a learned streaming Boolean acquisition policy against random selection at every budget.
- [ ] Weight subject–benchmark pairs equally when reproducing the official aggregate.
- [ ] Verify that every acquisition trajectory can still fill the 31-label budget as `items_remaining` shrinks.
- [ ] Replace or reconcile the locally preserved starter kit before packaging; its numeric top-five acquisition interface is stale.
- [ ] Handle empty strings, compatibility `None`, unseen categories, malformed free-form feature strings, and very long item text safely.
- [ ] Ensure deterministic, bounded runtime and a robust fallback prediction.
- [ ] Track every data, model, prompt, and software dependency for reproducibility.

Before submission:

- [ ] Put `model.py` and optional `labeling.py` at ZIP root.
- [ ] Load fitted state at import; do not expect a training callback.
- [ ] Guarantee every call returns a finite numeric value convertible to a native `float` in `[0, 1]`; explicitly return `float(...)` for portability.
- [ ] Test empty and populated `labeled` inputs.
- [ ] Test the four-field item schema, including stable anonymous `benchmark_id`.
- [ ] Test `acquisition_function(input, prediction, labeled, context) -> bool` and every documented context counter.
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
- Exact behavior when `acquisition_function()` raises, times out, or returns a non-Boolean value under the replacement streaming interface.
- Exact aggregate-leaderboard visibility and any tie-breaking rule for equal Brier ALC scores.
- Submission-count/rate limits, if any.
- The final technical-report template and page limit.
- Prize details.
- Exact Data Curator Award thresholds and judging process.

## 15. Source and update policy

This reference consolidates:

1. the official AIMS competition page, checked 17 September 2026;
2. the official public Measurement Data Bank dataset card;
3. the user-supplied “Building an AI Measurement Data Bank” guide dated 5 September 2026;
4. the user-supplied AIMS competition-page capture; and
5. the user-supplied Benchmark Inventory Curation Procedure;
6. the supplied starter kit, extracted locally at `starting_kit/` and inspected on 14 September 2026;
7. the official public `aims-foundations/paiec_baseline` repository, checked 17 September 2026; and
8. the local, non-published native Discord evidence archive and generated audit, captured 17 September 2026.

When new materials arrive, update this file and add a dated note below. Prefer sources in this order:

1. direct, current organizer communication,
2. current starter-kit code and validation fixtures,
3. current Codabench competition configuration,
4. current official AIMS competition page,
5. public dataset/curation documentation, then
6. this summary.

### Change log

- **2026-09-17:** Reopened the frozen brief at the user's request. Updated the deadline to 30 October, added `benchmark_id`, replaced numeric top-five acquisition with the streaming Boolean interface, documented the fixed 50/50 pools and nested `0/1/3/7/15/31` budgets, replaced single-budget Brier framing with pair-equal Brier ALC, corrected the cross-team sharing policy, added the public baseline repository, and incorporated evidence-backed CJMLE/CAIMIRA and LLM-judge caveats from the native Discord review.
- **2026-09-15:** Reference frozen. Routine updates are no longer expected; amendments require an explicit request or a material official rule change.
- **2026-09-15:** Downloaded and verified the gated Measurement Data Bank snapshot at commit `2338e6afea4dd6336e42b7b7bf3f7858398f4e15` (about 1.1 GB, 32 repository files) into `data/measurement-db/`.
- **2026-09-14:** Inspected and smoke-tested the supplied starter kit. Resolved missing values as empty strings; documented distinct-input prediction reuse, complete-group formative sampling, ECE diagnostics, worker isolation/concurrency, `prediction_config.json`, validation rules, and nonfatal adaptive-labeling fallback.
- **2026-09-14:** Initial consolidated reference created. Flagged the `null` versus empty-string inconsistency and all details that still require inspection of the starter kit.
