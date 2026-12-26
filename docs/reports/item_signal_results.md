# Where item difficulty fails: generalization and regularization

2026-09-23. Real-data evaluation complete; independent audit passed.
[Declared protocol](item_signal_plan.md), [V5 architecture](../architecture.md#v5),
[full evidence tables](../../artifacts/results/item-signal-c/evidence_summary.md).

## Main finding

The linear item head **can learn useful difficulty information for new items in
familiar domains**. The original regularization suppresses much of that signal.
But relaxing it does not solve benchmark-level cold start: the learned item
ordering largely fails to transfer, and larger item effects can hurt badly.
There is also a training-to-familiar-domain gap, consistent with some overfitting.

This is not evidence that the embeddings contain no difficulty information, nor
that a larger architecture will solve the problem. It narrows the bottleneck to
**generalization of the learned difficulty mapping**, rather than a simple failure
to fit anything. Missing execution context, domain-specific relationships, data
coverage, and the training objective remain plausible causes, not proven ones.

## 1. What we changed and held fixed

Same full Stage A features, same frozen local E5, same linear Rasch prediction,
same native outcomes, same pair-equal training, same identity calibration, and
same MAP online offset with prior SD 1. Subject L2 stayed 0.1, with identity
multiplier 10. Only item L2 varied: **0.0001, 0.001, 0.01, 0.1, 1**.
Item trust stayed one; there was no larger head or new feature search.

We ran five item-group folds, four outer domain folds, and nested inner domain
selection. All subjects, repeated trials and interactor variants of an item stay
together. Exact nonempty full-text duplicates are grouped too. No cross-domain
exact duplicate groups were found in this snapshot. Near duplicates were not
identified. Feature vocabularies are fitted on training inputs only.

There are **84 unique fitted models** and **114 evaluation configurations**:
60 inner penalty evaluations, 24 outer penalty/control evaluations, and 30
familiar-domain penalty/control evaluations. A model fitted on the same two
training domains is reused in the appropriate inner evaluations.

The 0.1 item-penalty arm reproduces the earlier anchor on all 420 pair–seed
acquisition curves: maximum ALC difference is about 2.8e-17. Earlier source files
and exported model hashes remain unchanged. Outputs are stored separately;
**no new model has been promoted or exported as a replacement submission**.

## 2. Training, new items, and new domains tell different stories

Within-pair binary AUC; 0.5 is chance ordering. These are pair-equal summaries
over 147 pairs, averaging available fold AUCs within each pair first.

| Item penalty | Training items, familiar-domain fits | New items, familiar domains | Same new items, unseen-domain models |
|---|---:|---:|---:|
| 0.0001 | 0.722191 | 0.624736 | 0.495817 |
| 0.001 | 0.647459 | 0.603176 | 0.513015 |
| 0.01 | 0.585786 | 0.560363 | 0.505855 |
| 0.1, original anchor | 0.559892 | 0.547823 | 0.509440 |
| 1 | 0.551215 | 0.537820 | 0.510403 |

The last two columns predict identical held-out items. The training populations
and sizes differ, so this is not a causal decomposition of domain shift. Familiar
subjects may appear on other training items; it is an item-generalization test,
not an unknown-subject competition estimate.

At item penalty 0.0001, Brier gain from item variation is:

- Training items: **+0.020961**.
- Unseen items in familiar domains: **+0.005550**.
- Matched unseen-domain items: **−0.010163**.

Here the comparator is a constant at the model's own mean prediction for that
evaluation pair. This isolates the contribution of varying predictions, not the
effect of refitting a different model. The separate refitted subject-only control
is retained below. Positive gain means item variation helps.

Restricting the matched comparison to the **140 acquisition-eligible pairs**
does not change the finding: familiar-domain AUC **0.626923**, unseen-domain
AUC **0.497729**; item gains **+0.005768** and **−0.010441**, respectively.

The small item holdouts are noisy: among 735 pair–fold rows, 14 have undefined
AUC because their observed outcomes contain only one class. Some small pairs
have as few as five held-out items. Undefined fold AUCs are excluded, not replaced
by 0.5; all pairs still contribute to Brier. Each of the 147 pairs has at least
one defined fold AUC. AUC is never computed by binarizing fractional targets.

## 3. The transfer problem is not uniform

At the weakest penalty, using matched held-out items:

| Domain | Familiar-domain AUC | Unseen-domain AUC | Familiar-domain item gain | Unseen-domain item gain |
|---|---:|---:|---:|---:|
| Multi-SWE-Bench | 0.589031 | 0.495699 | +0.000634 | −0.017498 |
| Real WebAgents | 0.636587 | 0.499186 | +0.004046 | −0.002075 |
| ResearchCodeBench | 0.708345 | 0.490193 | +0.020249 | +0.000215 |
| SWE-rebench | 0.569688 | 0.568592 | +0.002540 | +0.002706 |

ResearchCodeBench supplies especially strong familiar-domain item signal that
does not transfer in this setup. SWE-rebench is an exception to the ranking
collapse, but has only one subject. Its familiar-domain Brier at weak item L2 is
0.294766 versus 0.278266 for the refitted subject-only control: useful ranking
does not guarantee a useful absolute success level. This is why neither AUC nor
coefficient magnitude alone is a sufficient model-selection criterion.

## 4. Nested tuning did not improve the competition-style score

Lower Brier ALC is better. All rows below use 140 eligible pairs and three seeds,
420 curves in total, with the unchanged acquisition pools and six budgets.

| Procedure/control | ALC | Budget 0 | Budget 31 |
|---|---:|---:|---:|
| Fixed original full anchor, item L2 0.1 | 0.186558 | 0.207933 | 0.169557 |
| Nested selection of item L2 | 0.187586 | 0.210465 | 0.169807 |
| Fixed weak item L2 0.0001 | 0.201849 | 0.233160 | 0.177248 |
| Fixed strong item L2 1 | 0.186235 | 0.206803 | 0.169670 |
| Refitted subject-only control | 0.186194 | 0.206649 | 0.169688 |

Nested tuning is **0.001027 worse** than the matched fixed anchor. For context,
the earlier Stage A subject/item-trust selection scored 0.186405; this new
procedure does not beat it either. Fixed-arm outer comparisons are diagnostic;
we do not retroactively choose a winner or claim the small control advantage
will generalize to private domains.

Inner selection chose item L2 1 for Multi-SWE-Bench, Real WebAgents, and
SWE-rebench, and 0.01 for ResearchCodeBench. ResearchCodeBench is the clearest
selection failure: the choice favored by the other domains scores 0.229802 there,
versus 0.224801 for the original anchor and 0.223580 for the subject-only control.

At weak L2, removing item variation after fitting improves ALC from **0.201849
to 0.186711**. Thus much of the damage is in the item variation itself, not just
the jointly refitted subject/intercept terms. Conversely, at L2 0.01 budget-31
performance improves slightly while primary ALC worsens: late-budget success
alone is not the competition objective.

## 5. What we should do next

**Do not launch a broader penalty grid or jump to 2PL/MIRT yet.** More flexibility
already learns useful local patterns, but making those patterns larger is unsafe
on a new benchmark. The strongest penalty is a boundary choice in three folds;
we have not proved a global optimum. The refitted item-blind control exposes the
limiting case and gives little reason to spend a large budget tuning stronger
shrinkage alone.

The smallest discriminating next experiment is a **refitted item-group ablation
at both useful weak regularization and the old anchor**: structure only,
semantics only, and both. Keep this same within-domain versus unseen-domain
diagnostic. The earlier strong-penalty ablations could conceal a group's signal;
this run deliberately held feature groups fixed and cannot identify which group
causes the transfer failure. Do not use coefficient magnitude to answer that.

If both representations fail to transfer, the next modeling hypothesis is to
separate training-domain/pair success levels from **relative item difficulty**
when constructing the training objective or supervision. Training-only nuisance
offsets or within-domain difficulty/ranking targets are possibilities, not fixes
established by this experiment. Any derived targets need proper cross-fitting;
held-out outcomes must not supply new-domain difficulty labels.

After that, a nonlinear head or subject-dependent item model would require new
evidence and equally tuned controls. This study does not test nonlinear capacity,
prove interactions absent, identify missing execution context as the cause, or
establish performance on unknown subjects separately from unknown domains.

## 6. Engineering evidence and limits

- 81 tests pass, including a positive-control dataset with known transferable
  difficulty, held-out-label isolation, item grouping, independent penalties,
  repeated/fractional-score reconstruction, serialization, and missing-evidence
  rejection.
- All 84 fitted models converged; 19–651 iterations, maximum reported absolute
  optimizer gradient about 1.38e-5. This is numerical evidence, not a proof of
  statistical adequacy.
- Independent audit passed for all 114 evaluation configurations and 84 models:
  134,946 score checks reconstructed from original response rows, with maximum
  Brier error 1.8e-15. All 252 public-API comparisons and sampled direct-logit
  comparisons matched exactly. Splits, nested selections, matched-item scores,
  control penalties, fit hashes, and preservation of old exports were checked.
- The native categorical scope matches the previous anchor: 73,143 canonical
  inputs and 136,282 recorded responses. This is not a finding about every
  fractional-score collection in the full database; no native outcomes were
  thresholded within the included collections.
- These are four repeatedly examined public domains. Five item folds and three
  acquisition seeds do not create additional independent domains. The fixed
  feature/subject settings were chosen during earlier public-data development.
- Empirical repeated-response variance is retained in Brier. It is not declared
  to be the true irreducible noise floor.

Implementation: [study](../../src/benchsight/item_signal.py),
[runner](../../scripts/run_item_signal.py), [audit](../../scripts/check_item_signal.py),
[report generator](../../scripts/report_item_signal.py), [tests](../../tests/test_item_signal.py).
Generated evidence: [summary](../../artifacts/results/item-signal-c/evidence_summary.md),
[manifest](../../artifacts/results/item-signal-c/manifest.json),
[verification](../../artifacts/results/item-signal-c/verification.json).
