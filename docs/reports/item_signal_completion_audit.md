# Completion audit: first two item-signal experiments

2026-09-23. Objective: implement the training/familiar-domain/unseen-domain
diagnostic and the independent item-regularization sweep, then gather evidence
for the next model decision. This is not a goal to achieve a better score or to
implement the proposed next architecture.

| Requirement | Authoritative evidence | Result |
|---|---|---|
| Inspect current code/data and preserve old work | Existing predictor, features, simulator and architecture inspected; historical source/model hashes in verification | Pass |
| Record choices before real-data results | `item_signal_plan.md`; run manifest fixes configuration, source, data and encoder revision | Pass |
| Training-item fit versus unseen items in familiar domains | Five group-fold fits per penalty and refitted control; train/test prediction files and static metrics | Pass |
| Unseen-domain generalization | Four outer holdouts, all five fixed penalties and subject-only controls | Pass |
| Keep subjects, repeats and variants of an item together | `assignments.parquet`; exact source-item/text union; all 114 evaluation splits checked; synthetic duplicate/variant tests | Pass |
| Compare identical held-out items across the two generalization regimes | `matched_items.parquet`; matched Brier independently reconstructed by audit | Pass |
| Separate item and subject regularization | Five item penalties; subject L2 fixed 0.1, identity multiplier 10; every saved model configuration checked | Pass |
| Hold representation, prediction and online update fixed | Same five full-anchor groups and local E5; identity calibration, MAP prior SD 1; no interaction/nonlinear branch | Pass |
| Keep item trust one during diagnosis | Full raw logits scored for every penalty; centered-flat recorded separately, never substituted into penalty selection | Pass |
| Include item-blind controls | Subject-only refits for all nine outer/within training splits; centered-flat evaluation for all 114 configurations | Pass |
| Do not tune against outer labels | 60 inner candidate evaluations; four saved selections recomputed from inner scores; synthetic changed-outer-label test | Pass |
| Preserve fractional outcomes and repeated-response variance | Canonical moments independently reconstructed from raw rows; fractional/repeated unit tests; no thresholding | Pass |
| Report ranking as well as probability quality | Pair-level AUC, Brier, soft CE, variance/covariance, item gain, coverage; binary-only AUC with undefined folds retained as missing | Pass |
| Competition-style acquisition scores | Six budgets, three seeds, 140 eligible pairs; 420 curves for each outer arm/procedure | Pass |
| Audit real-data execution rather than rely on unit tests | 84 unique converged fits; 114 evaluation configurations; 134,946 score checks, max error 1.72e-15 | Pass |
| Verify actual prediction API | 252 real public-API comparisons, max error zero; sampled feature/runtime logits also match exactly | Pass |
| Preserve earlier results | Three historical exports and source sets unchanged; new 0.1 arm matches all old-anchor curves within 2.8e-17 | Pass |
| Explain weaknesses and the next step without overclaiming | Results distinguish local signal, fit gap, transfer failure, selection failure, domain exceptions and unresolved causes | Pass |
| Maintain architecture log and runnable entry points | V5 Mermaid diagram/equations/results; learning log; README; runner, auditor, reporter and tests | Pass |
| Do not silently broaden scope or promote a model | No 2PL/MIRT/nonlinear experiment, new acquisition policy, data collection, or replacement submission export | Pass |

Main evidence:

- [Verification](../../artifacts/results/item-signal-c/verification.json)
- [Manifest](../../artifacts/results/item-signal-c/manifest.json)
- [Generated tables](../../artifacts/results/item-signal-c/evidence_summary.md)
- [Interpretation and next-step proposal](item_signal_results.md)
- [Tests](../../tests/test_item_signal.py)

The experiment and real-data audit commands both exited successfully. The full
test suite passes 81 tests, including the synthetic positive control and complete
small-study/report/audit workflow. There is no required model improvement hidden
inside the completion claim: the requested evidence is gathered even though
nested penalty tuning did not beat the anchor. Proposed feature-group and
relative-difficulty follow-ups are explicitly outside this completed objective.
