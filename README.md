# Benchsight: predicting AI benchmark outcomes before you run them

> Research code and a written report for the **Predictive AI Evaluation
> Competition** (Stanford AIMS, 2026). The task: given an AI system, a
> benchmark item, their attributes and a handful of revealed labels, predict
> whether the system will solve the item.

![Brier ALC by procedure](docs/assets/brier_alc_by_procedure.png)

---

## TL;DR

| | |
| --- | --- |
| **Problem** | Forecast success on unseen subject × item pairs across agentic benchmarks (Multi-SWE-Bench, SWE-Rebench, Real-WebAgents, ResearchCodeBench), with a label budget of 0–31 per pair |
| **Approach** | A calibrated **hierarchical item-response (Rasch) model** gives an item-specific zero-label prior. It is then adapted conservatively, by MAP, to the labels revealed for the pair |
| **Best result** | **Nested tuned MAP Rasch: 0.1904 Brier ALC**, vs 0.2048 for a strong beta-binomial baseline and 0.25 for constant 0.5 |
| **Rigor** | Pre-registered protocols, benchmark-held-out nested cross-validation, grouped feature ablations, completion audits, hash-verified historical readers. 81 automated tests |
| **Honest finding** | Item difficulty is learnable *within* a domain, but **doesn't transfer to unseen domains** (ranking AUC 0.50). The gains are concentrated in cold start |
| **Write-up** | A 59-page report, [*Theory, Methods and Experiments*](output/pdf/benchsight-theory-methods-and-experiments.pdf), plus a [beginner's handbook](output/pdf/benchsight-beginners-handbook.pdf) |

## 1. Problem setup

For each benchmark, a *subject* (a model plus its agent configuration) and an
*item* (a task) form a pair whose outcome may be binary or fractional.

At test time the predictor sees:

- subject attributes;
- item attributes (text, structure, metadata);
- **B ∈ {0, 1, 3, 7, 15, 31}** revealed labels from the same subject–benchmark pair.

The score is **Brier ALC**: Brier error averaged across label budgets, with
each pair weighted equally. Lower is better.

## 2. Method

```mermaid
flowchart LR
    A[Subject attributes<br/>identity · config · dates] --> R
    B[Item features<br/>structure · words · semantic encoder] --> R
    R[Feature Rasch prior<br/>θ_subject − b_item<br/>L2 + identity penalty] --> C[Calibration]
    C --> M[MAP adaptation<br/>to revealed labels<br/>prior SD = 1]
    L[(B revealed labels<br/>from this pair)] --> M
    M --> P[Calibrated P solve]
```

1. **Zero-label prior.** A logistic Rasch model with feature-parameterized
   subject ability and item difficulty. Strong L2 regularization, plus a 10×
   penalty on subject-identity terms, stops it from memorizing.
2. **Conservative adaptation.** The pair's ability offset is updated by MAP as
   labels arrive. Shrinkage matters most at tiny budgets.
3. **Selection discipline.** Every hyperparameter and feature group is chosen
   by **nested, benchmark-held-out** validation. A stage is never promoted
   after looking at its outer-fold results.

## 3. Results

### 3.1 Where the gains come from

![Brier by label budget](docs/assets/brier_by_budget.png)

- **Test-time pair evidence is extremely valuable.** Every adaptive method
  converges to about 0.170 by B31.
- **The item-aware prior wins in cold start:** 0.217 at B0, vs 0.267 for the
  beta-binomial baseline.
- **Constant 0.5 is a real guardrail.** A raw empirical mean is *worse* than
  0.5 at B1 (0.315).

### 3.2 Feature ablations (Experiment 002)

The grouped feature ablations gave two findings:

- **Item structure and item words help:** removing them hurts by +0.0078 and
  +0.0026 ALC.
- **Raw item metadata and subject identity hurt:** removing them *improves*
  ALC by −0.0128 and −0.0090. This led to the identity penalty and to
  training on categorical features only.

### 3.3 Item generalization (Stage C): the key limitation

![Item generalization AUC](docs/assets/item_generalization_auc.png)

With weak regularization, the item-difficulty signal ranks:

- training items well (AUC 0.72);
- unseen items in a familiar domain moderately (0.62);
- items from a **new domain** no better than chance (0.50).

The useful item signal is local. Transfer across domains is the open problem,
and the proposed next step is training-only relative-difficulty supervision.

## 4. Engineering for trustworthy research

- **Pre-declared protocols** for every stage (feature trust, feature
  refinement, item signal), written *before* the runs, with completion audits
  after them.
- **Resumable, hash-verified runs.** Historical readers verify every
  source and data hash and the cache keys, so earlier stages stay auditable
  after new modules land.
- **Measurement DB audit** of the competition data before modelling.
- **81 tests** covering the evaluator, the submission interface and the models.

## 5. Reproduce

```bash
uv sync --group dev            # Python 3.11–3.12; add --extra semantic for the encoder
uv run pytest -q               # 81 tests
uv run python scripts/run_rasch_study.py --help
```

The full Measurement DB isn't committed; `data/measurement-db.REVISION` pins
the version used. The official starter kit is in `vendor/starting_kit/`. Rules
are summarized in [`CHALLENGE.md`](CHALLENGE.md).

## 6. Repository map

| Path | Contents |
| --- | --- |
| `src/benchsight/` | Data loading, evaluator, Rasch and adaptive models, feature pipelines |
| `scripts/` | Run, check and report scripts for each pre-declared study |
| `tests/` | 81 tests |
| `docs/reports/` | [Learning log](docs/reports/competition_learning_log.md), study plans, results and audits |
| `docs/architecture.md` | Living architecture: equations, variable glossary, version history |
| `output/pdf/` | The full report and the beginner's handbook |
| `docs/technical_reference.md` | The previous detailed README: per-stage commands and outputs |
