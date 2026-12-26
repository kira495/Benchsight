# Benchsight architecture log

Current research snapshot: **[V5 — item generalization and separate regularization](#v5)**.
Latest separate model export remains **[V4](#v4)**; V5 is a diagnostic, not a promoted model.
Retained comparison baselines: **[V3 / Stage A](#v3)** and **[V2](#v2)**.
Updated 2026-09-23 from the implementation and saved experiment artifacts.

This is the living reference for **what exists, how predictions are made, which
quantities are learned, and what information is still weak or absent**. Experiment
questions and results belong in the [learning log](reports/competition_learning_log.md);
this document explains the machinery behind them.

Diagrams use Mermaid. Open this file in a Mermaid-capable Markdown preview to see
rendered diagrams; the equations and tables also stand on their own. Version
labels below are documentation snapshots, not Git releases.

| Snapshot | Architecture | Status |
|---|---|---|
| [V5](#v5) | Fixed feature Rasch; separate subject/item L2; grouped-item and nested-domain diagnostics | Evaluated and audited; local item signal improves, transfer fails; no model promoted |
| [V4](#v4) | Fifteen finer groups, difficulty additions, shared-item gate, 63-coefficient interaction | Evaluated and audited; all real-data gates closed; latest export remains additive |
| [V3](#v3) | Controlled subject functions and centered post-fit item shrinkage | Stage A evaluated and verified; better selected ALC than Stage B |
| [V2](#v2) | Feature Rasch + frozen semantic item features + scalar online adaptation | Earlier preserved research baseline |
| [V1](#v1) | Feature Rasch with lexical/structural features and grouped ablations | Earlier implemented baseline |
| [V0](#v0) | Item-blind baselines, especially Beta shrinkage | Implemented comparison/control |
| Future | Stronger identity shrinkage, better difficulty features, 2PL or multidimensional IRT | Not implemented by the completed study |

## How to read the diagrams

- **Observed:** supplied subject/item fields or explicitly acquired outcomes.
- **Learned offline:** coefficients fitted using permitted training data.
- **Frozen:** pretrained encoder; its weights are not updated here.
- **Updated online:** one offset estimated from the supplied acquired labels.
- **Absent:** information or a modeling mechanism we do not currently have.

“Subject” means the evaluated AI system/configuration, not a human participant.
A “pair” means a subject–benchmark combination, not one subject–item response.

<a id="v5"></a>
## V5 — locate item-signal failure before changing capacity

2026-09-23. Implemented, real-data evaluated, and independently audited.
This changes the experiment topology and regularization, not the prediction
equation or the available features. Old exports are preserved.

```mermaid
flowchart TD
    DB["Native categorical outcomes and visible inputs"] --> GROUP["Item groups: source item ID plus exact full-text duplicates"]
    GROUP --> WITHIN["Five group folds: train on four, test on one"]
    GROUP --> DOMAIN["Four domain holdouts; purge overlapping item groups"]
    DOMAIN --> INNER["Inner domain holdouts choose item penalty without outer outcomes"]
    WITHIN --> FIT["Same linear ability and difficulty functions"]
    INNER --> FIT
    LS["Fixed subject L2 = 0.1; identity multiplier 10"] --> FIT
    LI["Item L2 sweep: 0.0001 to 1"] --> FIT
    FIT --> TRAIN["Training-item diagnostics: resubstitution, not generalization"]
    FIT --> TEST["Unseen items in familiar domains"]
    FIT --> OUT["Unseen-domain prediction and acquisition ALC"]
    TEST --> MATCH["Compare familiar vs unseen-domain models on identical held-out items"]
    OUT --> MATCH
    FIT --> CONTROL["Refitted subject-only and centered-flat controls"]
    CONTROL --> EVIDENCE["Item gain, within-pair rank, fit gap, transfer gap"]
    TRAIN --> EVIDENCE
    MATCH --> EVIDENCE
```

\[
z=c+u^\top\phi_s-v^\top\psi_i,\qquad p^{(k)}=\sigma(z+\delta^{(k)}),
\]
\[
L=\sum_q\omega_q[\log(1+e^{z_q})-\bar y_qz_q]
+\frac{\lambda_s}{2}(10\|u_{identity}\|^2+\|u_{config}\|^2+\|u_{time}\|^2)
+\frac{\lambda_i}{2}(\|v_{structure}\|^2+\|v_{semantic}\|^2).
\]

Observed inputs, frozen E5, offline coefficients, and the online scalar offset
are unchanged from the full Stage A anchor. Lambda_s is fixed at 0.1;
lambda_i is selected within the training-side validation only. Item trust stays
one. Unlike post-fit item shrinkage, changing lambda_i can change learned item
ranking. Identity's absolute penalty stays 1 while item penalties change.

All subjects, interactors, and repeats of an item group remain in one fold.
Familiar-domain tests can contain subjects seen on other items; they diagnose
item generalization and are not unknown-subject competition estimates. Matched
item evaluation reduces item-mix confounding, but different training populations
and training sizes remain. Exact duplicates are grouped; near duplicates are not.

Training metrics, unseen-item metrics, and held-out-domain metrics are explicitly
separate. Fractional targets and empirical repeated-response variance are retained.
The refitted subject-only control changes the fit; the centered-flat control
removes learned item variation at inference while preserving the training-average
logit. Both are needed to identify where apparent improvements come from.

Source: [item_signal.py](../src/benchsight/item_signal.py).
Protocol: [item signal plan](reports/item_signal_plan.md).
Run: `.venv-modeling/bin/python scripts/run_item_signal.py`.
Audit: `.venv-modeling/bin/python scripts/check_item_signal.py`.
Output: `artifacts/results/item-signal-c`. No new all-public submission is exported.

### V5 measured outcome and remaining weak quantities

At item L2 0.0001, within-pair AUC is **0.722191** on training items,
**0.624736** on unseen items in familiar domains, and **0.495817** on those same
held-out items with unseen-domain models. Corresponding item-variation Brier
gains are +0.020961, +0.005550, and −0.010163. Thus the existing linear item
function can learn local signal; its learned mapping does not transfer reliably.
The training–validation gap also indicates some overfitting. Different training
populations/sizes and missing context prevent attributing the entire gap to a
single cause. Subject cold start is not separately tested here.

Nested item-penalty selection scores **0.187586 ALC**, worse than the unchanged
full anchor's **0.186558** and Stage A's **0.186405**. It selects item L2 1 in
three outer contexts and 0.01 in the ResearchCodeBench context. Neither broader
hyperparameter search nor a bigger architecture is justified by this result
alone. A proposed next diagnostic is refitting structural-only versus
semantic-only versus combined item groups at weak and anchor penalties; this
has **not** been run by V5.

All 84 fits converged. The audit checks 114 evaluations, reconstructs 134,946
scores (maximum error 1.8e-15), and matches 252 public-API predictions exactly.
81 tests pass. The old anchor is reproduced to 2.8e-17 ALC, and V2/Stage A/Stage B
source and model hashes remain unchanged. See the
[findings and next-step rationale](reports/item_signal_results.md),
[full tables](../artifacts/results/item-signal-c/evidence_summary.md), and
[audit](../artifacts/results/item-signal-c/verification.json).

<a id="v4"></a>
## V4 — finer features and gated small interactions

2026-09-22. Implemented, evaluated, and independently audited.
V2 and Stage A artifacts remain unchanged.

```mermaid
flowchart TD
    S["Observed subject fields"] --> SF["Nine subject feature groups"]
    I["Observed item text and language metadata"] --> IF["Six existing item groups plus optional difficulty additions"]
    SF --> F["Learned additive ability f(s)"]
    IF --> G["Learned centered difficulty g(i)"]
    F --> Z["c* + f(s) - kappa*g(i) + h(s,i)"]
    G --> Z
    S --> A["Seven fixed numeric subject descriptors; training-only scaling"]
    I --> T["Nine fixed task descriptors; training-only scaling"]
    A --> H["Optional learned h(s,i) = a(s) transpose W t(i)"]
    T --> H
    H --> Z
    R["Training-side held-out residuals"] --> MATCH["Match subjects on identical visible items"]
    MATCH --> CHECK["Replicate subject-by-task contrast across two item halves"]
    CHECK --> TRIAL["If support gate opens: test three interaction penalties in inner validation"]
    TRIAL --> H
    Z --> P["sigmoid(logit + online MAP offset)"]
```

The lower branch controls whether an interaction is *tested and selected*;
it is not computation performed for each query. All gate and selection data
exclude the relevant outer benchmark.

The five existing feature groups are partitioned into 15 groups:

- Subject names, provider/family, size, morphology, harness, reasoning/budgets,
  sampling, calendar dates, and model age.
- Item length, formatting/density, task cues, and first/mean/last semantic vectors.

This partition adds no information. Tests check exact reconstruction of the
original feature matrices and equivalent fitting. Each removal refits the head;
original penalties and semantic normalization are preserved.

Three genuinely additional feature groups are tested individually and together:
visual requirements, action/constraint requirements, and observed language.
They are bounded outcome-blind counts or allowlisted metadata, not oracle
difficulty. These proxies follow Stage A residual patterns and may still fail.

The optional interaction changes the equation to:

\[
p=\sigma(c^*+f(s)-\kappa g(i)+a(s)^\top Wt(i)+\delta).
\]

\(a(s)\) has seven numeric descriptors; \(t(i)\) has nine task cues. Their
centering/scaling statistics are fitted only on training inputs. \(W\) has at
most 63 learned coefficients. It is regularized separately, never learned from
the acquired labels, and never indexed by anonymous subject/item IDs.
The item scale \(\kappa\) affects additive difficulty only, not \(W\).
Unlike the additive head, a selected interaction can change item ranking by
subject. The online update remains the same single scalar offset.

The shared-item gate requires replicated subject-pair/task contrasts on separate
content-hashed halves, sufficient items, sufficient subject pairs, and sufficient
subjects. Subject pairs overlap, so this is an exploratory support criterion,
not a significance test. Exact thresholds and all 66 additive candidates are
predeclared in the [Stage B protocol](reports/feature_refinement_plan.md).

Implementation: [features](../src/benchsight/refined_features.py),
[residual gate](../src/benchsight/residual_gate.py),
[study](../src/benchsight/feature_refinement.py).
Run: `.venv-modeling/bin/python scripts/run_feature_refinement.py`.
Output: `artifacts/results/feature-refinement-b`.

### V4 measured outcome

Stage B selected ALC is **0.186518**, compared with **0.186405** for Stage A.
It is not promoted over Stage A. Finer refitted ablations show date/age information
helping, broad task-keyword cues often hurting, and small mixed gains from visual
and language additions. Action-count additions usually hurt.

All five shared-item gates closed; the highest replication fraction was about
0.322, below the declared 0.65 threshold. The interaction branch is implemented
and synthetic-tested but **was not fitted or selected on real data**. This is a
conditional decision, not proof that interactions are absent.

The final-public export retains all subject subgroups, removes item cues, uses
item scale zero, and has no interaction or added requirement groups. It is
therefore item-blind at inference despite fitting item structure offline.
Its inner selection score 0.186298 must not be presented as outer performance.

74 tests pass. All 88 fixed outer refits and five selection/gate contexts passed
audit; 96 real public-API comparisons matched exactly. See the
[complete results](reports/feature_refinement_results.md) and
[audit](../artifacts/results/feature-refinement-b/verification.json).

<a id="v3"></a>
## V3 — controlled subject functions and item trust

Historical Stage A snapshot; its follow-up is now completed in V4 above.

2026-09-22. Stage A implemented, real-data evaluated, and independently audited.
This does not yet replace the V2 exported baseline. The full follow-up also
requires residual-led finer feature experiments and a conditional interaction
test; these are not implemented merely by adding item shrinkage.

```mermaid
flowchart TD
    S["Subject fields"] --> F["Inner-selected function: none / config-time / full"]
    F --> AB["Scalar ability f(s)"]
    I["Same semantic and structural item features as V2"] --> B["Fitted difficulty b(i)"]
    TRAIN["Permitted training inputs and count weights"] --> M["Training mean difficulty m"]
    B --> CENTER["Centered difficulty g(i) = b(i) - m"]
    M --> CENTER
    C["Fitted intercept c"] --> CS["Reference intercept c* = c - m"]
    M --> CS
    CENTER --> TRUST["Inner-selected kappa: 0 / .25 / .5 / .75 / 1"]
    AB --> Z["Logit = c* + f(s) - kappa*g(i)"]
    CS --> Z
    TRUST --> Z
    LAB["Acquired inputs scored with the same scaled model"] --> DEL["MAP offset delta"]
    Z --> P["Prediction = sigmoid(logit + delta)"]
    DEL --> P
```

\[
g(i)=b_i-m,\quad c^*=c-m,\quad
p=\sigma(c^*+f(s)-\kappa g(i)+\delta),\quad
m=\sum_q\omega_q b_q.
\]

Here \(\kappa\) is **item trust**, not the Beta control's prior strength.
It is chosen after fitting the backbone. Scaling during fitting would let the
item coefficients absorb the scale and confound this comparison with regularization.
Centering uses training data only and keeps the training-average base logit fixed.
At \(\kappa=1\), the original head is recovered exactly; at zero, item differences
vanish. Positive shrinkage changes confidence but not ranking.

Subject alternatives are separately refitted: no subject groups gives \(f=0\);
configuration/time removes identity; full retains all three groups. Removing
subject features may also change fitted item coefficients, because the head is
jointly trained. All other settings match the fixed V2 final configuration.

For each outer domain, score the 3-by-5 grid on inner held-out benchmarks.
First select the subject function at full item trust, then select item trust for
that function. Save selection before outer scoring. The same scaled coefficients
are used for query and acquired-input logits; the acquired offset is recomputed.
The serialized Stage A model uses the existing prediction API.

Implementation: [feature_trust.py](../src/benchsight/feature_trust.py).
Protocol and unfinished scope: [feature trust plan](reports/feature_trust_plan.md).
Run with `.venv-modeling/bin/python scripts/run_feature_trust.py`.
Outputs go to `artifacts/results/feature-trust-a`; V2 files are preserved.
These are conditional development results: the fixed V2 anchor was selected
using previously examined public domains, so this is not an untouched test of
the entire research history.

### V3 Stage A results and limitations

The three-by-five grid ran in all four outer folds, with five selection contexts
including the final all-public fit. The all-public Stage A artifact selects
configuration/time and \(\kappa=0\); it is effectively item-blind. It is saved
separately as [stage_a_model.joblib](../artifacts/results/feature-trust-a/stage_a_model.joblib),
not silently substituted for V2.

| Controlled procedure | ALC | Budget 31 |
|---|---:|---:|
| Fixed full-subject anchor, full item effect | 0.186558 | 0.169557 |
| Select subject function, retain full item effect | 0.186465 | 0.169544 |
| Select subject, then select item trust | 0.186405 | 0.169702 |

The new controlled gain is small (about 0.000153 ALC versus the fixed anchor),
and shrinkage worsens budget-31 performance. Do not attribute the much larger
difference versus V2's 0.194398 procedure to these changes: that procedure selected
different backbone configurations in different folds. The 0.186558 anchor here
also matches V2's final-public selection score, precisely because the anchor
was chosen using these previously examined domains.

Refitted no-subject/full-item is worse than the full-subject anchor (0.187902
versus 0.186558). Thus the earlier identity-ablation observation is not a universal
reason to delete subject information. Positive-scale item AUC remains weak:
about 0.516 / 0.511 / 0.476 / 0.528 for the four domains under the full anchor.

Training-side residuals show task-hint-dependent errors and between-subject
variation. For example, image-hint residual contrasts in ResearchCodeBench average
about −0.073 across 31 supported subjects; code-fence contrasts in Multi-SWE-Bench
have between-subject SD about 0.090 across 81 subjects. These are descriptive,
noisy text tags; different subjects may face different item mixes. This motivates
matched-item checks and finer feature experiments, not an already-proven interaction.
Task-type/domain metadata are missing for every one of the 73,143 categorical
canonical inputs; language metadata exist for 56,541.

Verification: 65 tests passed; 96 public-API comparisons matched saved predictions
exactly; independently reconstructed Brier differed by at most \(5.3\times10^{-16}\).
See [Stage A audit](../artifacts/results/feature-trust-a/verification.json),
[results](../artifacts/results/feature-trust-a/feature_trust_summary.md), and
[experiment entry](reports/feature_trust_stage_a.md).

<a id="v2"></a>
## V2 — current exported architecture

### 1. The short explanation

We turn subject features into **one ability number**, and item features into
**one difficulty number**. Their difference, plus an intercept, determines the
initial prediction. Acquired outcomes adjust **one shared offset for the current
subject–benchmark pair**. They do not teach the model a new item ranking.

The rich feature vectors are compressed into two scalars before prediction.
This is the central architectural limitation to understand.

| Setting | Current exported value |
|---|---|
| Training scope | Four collections marked categorical; not a row-level binary filter |
| Subject groups | Identity, configuration, time |
| Item groups | Structure, semantic vectors |
| Excluded item groups | Word TF–IDF, character TF–IDF, metadata |
| Learned head | 2,222 coefficients + one global intercept |
| Regularization | L2 = 0.1; subject-identity penalty multiplier = 10 |
| Calibration | Identity: intercept 0, slope 1 |
| Online adaptation | MAP scalar offset, Gaussian prior SD = 1 |
| Item discrimination | Fixed at 1; this is Rasch, not feature 2PL |
| Subject–item interaction | None beyond ability minus difficulty |
| Encoder | Frozen `intfloat/multilingual-e5-small` |
| Packaging | Local research artifact; not a standalone competition ZIP |

Source of truth: [final model manifest](../artifacts/results/rasch-v2/final_model_manifest.json)
and [serialized model](../artifacts/results/rasch-v2/final_model.joblib).
The multiplier also applies to item metadata in candidates containing that group;
the current model has no metadata group.

### 2. Prediction data flow

```mermaid
flowchart TD
    S["Observed subject fields"] --> SF["Subject features phi: 1,053 values"]
    SF --> TH["Learned linear head: ability theta"]
    I["Observed item text"] --> ST["Structure: 17 values"]
    I --> W["Select at most 8 token windows"]
    W --> E["Frozen E5 encoder: 384 values per window"]
    E --> H["First / mean / last pooling: 1,152 values"]
    ST --> IF["Item features psi: 1,169 values"]
    H --> IF
    IF --> DI["Learned linear head: difficulty b"]
    TH --> Z["Raw logit z = c + theta - b"]
    DI --> Z
    C["Learned global intercept c"] --> Z
    Z --> CAL["Calibrated logit ell; currently ell = z"]
    CAL --> OUT["Prediction = sigmoid(ell + delta)"]
    LAB["Supplied acquired inputs and outcomes"] --> MATCH["Match current subject and benchmark"]
    MATCH --> LZ["Score acquired inputs using the same fixed model"]
    LZ --> DEL["Online MAP offset delta"]
    MATCH --> DEL
    PRIOR["Gaussian offset prior; SD = 1"] --> DEL
    DEL --> OUT
```

At budget zero, MAP gives `delta = 0`. At positive budgets, acquired labels
change only `delta`: the feature encoders, global coefficients, and calibration
remain fixed. The same offset is added to every query item for that pair.

The public research interface is `predict_input([subject, item], labeled=None)`,
backed by `predict_many`. Inputs are flattened to allowlisted fields. Evidence
is supplied by the caller on each call; the model does not accumulate a hidden
history of acquired labels. Internal caches reuse feature computations only.
Benchmark IDs support splitting, grouping, and label matching; they are not a
learned benchmark-ID feature in the head.

### 3. Symbols, variables, and where they come from

| Symbol | Meaning and shape | Where it comes from / limitation |
|---|---|---|
| \(s,i,d\) | Subject, item, benchmark | Identifiers for organization; not automatically predictive features |
| \(x_s,x_i\) | Raw visible subject/item fields | Observed; may be missing or incomplete |
| \(\phi_s\) | Subject vector, 1,053 values | Identity 1,021 + config 26 + time 6 |
| \(\psi_i\) | Item vector, 1,169 values | Structure 17 + semantic 1,152 |
| \(u,v\) | Subject/item coefficient vectors | Learned offline, jointly with the intercept |
| \(\theta_s\) | Scalar predicted ability | \(u^\top\phi_s\); not measured absolute capability |
| \(b_i\) | Scalar predicted difficulty | \(v^\top\psi_i\); same item ranking for all subjects |
| \(c\) | Global intercept | Learned offline, unpenalized |
| \(z_{si}\) | Raw logit | \(c+\theta_s-b_i\) |
| \(\alpha,\gamma\) | Calibration intercept and positive slope | Current values 0 and 1; affine calibration was tested |
| \(\ell_{si}\) | Calibrated logit | \(\alpha+\gamma z_{si}\) |
| \(A_k,y_j\) | Matching acquired inputs and outcomes | Actual supplied observations; \(y_j\in[0,1]\) |
| \(\delta_{sd}^{(k)}\) | Online pair offset | One inferred scalar; no item-specific update |
| \(\tau\) | Prior SD for that offset | Selected hyperparameter; currently 1 |
| \(\lambda,m_g\) | L2 strength and group multiplier | Selected hyperparameters, not response features |
| \(\hat p_{si}^{(k)}\) | Success probability / expected normalized outcome | Scalar in \([0,1]\); no full uncertainty estimate |

Feature counts are for the final all-public fit, not every validation fold.
Vocabulary-dependent dimensions can differ across folds.

The names “ability” and “difficulty” describe their predictive roles. Their
absolute levels are not independently identified measurements of intelligence or
intrinsic task hardness. Regularization and encoding affect how effects are
allocated between coefficients and intercept.

### 4. Prediction and adaptation equations

The offline head is:

\[
\theta_s=u^\top\phi_s,\qquad b_i=v^\top\psi_i,\qquad
z_{si}=c+\theta_s-b_i.
\]

Calibration and online adaptation give:

\[
\ell_{si}=\alpha+\gamma z_{si},\qquad
\hat p_{si}^{(k)}=\sigma\!\left(\ell_{si}+\hat\delta_{sd}^{(k)}\right),
\qquad \sigma(t)=\frac{1}{1+\exp(-t)}.
\]

MAP adaptation uses the Gaussian prior \(\delta\sim N(0,\tau^2)\):

\[
\hat\delta=\underset{\delta}{\arg\min}\left\{
\sum_{j\in A_k}\left[\log(1+\exp(\ell_{sj}+\delta))
-y_j(\ell_{sj}+\delta)\right]+\frac{\delta^2}{2\tau^2}
\right\}.
\]

The code solves the unique root:

\[
\sum_{j\in A_k}\left[y_j-\sigma(\ell_{sj}+\delta)\right]
-\frac{\delta}{\tau^2}=0.
\]

The label terms are **summed**, not averaged, so more labels outweigh the prior
more strongly. The bracketed root solver handles all-success/all-failure prefixes
without letting the offset diverge.

An implemented but **not currently selected** alternative averages predictions
over the one-dimensional offset posterior:

\[
\hat p_{si}^{(k)}=\int\sigma(\ell_{si}+\delta)
p(\delta\mid A_k)\,d\delta.
\]

That accounts for offset uncertainty only, not uncertainty in features,
coefficients, or missing execution context. Even at zero labels, posterior
averaging need not equal the MAP prediction.

**What cannot change:** for two items in the same subject–benchmark pair,

\[
(\ell_{si}+\delta)-(\ell_{sj}+\delta)=\gamma(b_j-b_i).
\]

Ability and offset cancel. Every subject therefore shares the same ordering of
identically represented items. For example, logits −1 and +1 predict about
0.269 and 0.731; an offset +0.5 changes them to 0.378 and 0.818, preserving order.
Acquisition can correct the success level, but cannot discover that one model is
good at algebra and another at geometry.

Implementation: [Rasch head](../src/benchsight/rasch.py),
[calibration and posterior adaptation](../src/benchsight/calibration.py).

### 5. What the features actually see

Subject identity includes normalized names, provider/family information, name
character patterns, model configuration, and explicitly available parameter
information. Configuration includes allowlisted harness/version and generation
or reasoning settings. Time includes release/access-date-derived values and
missingness indicators. These are imperfect proxies for capability, not measured
domain skills. Missingness indicators do not supply the missing information.
Unseen exact categories have no separately learned effect, although shared name
patterns and metadata can still contribute.

The semantic item pipeline is:

```mermaid
flowchart LR
    T["Full cleaned item text"] --> TOK["Tokenize without initial truncation"]
    TOK --> WIN["At most 8 evenly spaced windows; up to 480 content tokens each"]
    WIN --> Q["Add query prefix and special tokens; max 512 tokens"]
    Q --> ENC["Frozen local E5"]
    ENC --> POOL["Masked mean and normalize each 384-vector"]
    POOL --> JOIN["Concatenate first, normalized mean, last"]
    JOIN --> NORM["Normalize 1,152-vector"]
    NORM --> B["Linear contribution to difficulty"]
```

First and last windows are included. For a one-window item, the three pooled
components coincide. This bounds encoder work, but **does not read every token
of a 100k-character item**. Structural features retain full character length,
while many textual cues use a bounded 8,192-character head/tail sample.

The encoder is frozen at revision
`614241f622f53c4eeff9890bdc4f31cfecc418b3`, loaded offline from local files.
Semantic cache keys include full cleaned text, encoder revision, and preprocessing;
they do not include labels. The small serialized head references external encoder
assets and local paths: exporting `joblib` alone is not deployment packaging.

Frozen semantic representations can express textual similarity. We have not
trained the encoder itself to represent task difficulty, hidden-test failure,
repository state, or agent–environment compatibility.

Implementation: [features](../src/benchsight/features.py),
[semantic encoder](../src/benchsight/semantic.py).

### 6. Training architecture and measurement handling

```mermaid
flowchart TD
    DB["Measurement DB collections"] --> CAN["Canonical visible inputs plus linked response rows"]
    CAN --> SPLIT["Select permitted training collections; exclude held-out domains"]
    SPLIT --> VIS["Allowlisted visible fields only"]
    VIS --> FE["Training-only fitted feature encoders; frozen semantic encoder"]
    FE --> BLOCK["Factored feature blocks: unique values plus row indices"]
    SPLIT --> TARGET["Response count and native mean outcome per input"]
    BLOCK --> LOSS["Pair-equal soft cross-entropy plus group L2"]
    TARGET --> LOSS
    LOSS --> FIT["L-BFGS-B learns coefficients and intercept"]
    FIT --> CALFIT["Optional training-only cross-fitted calibration"]
    CALFIT --> SAVE["Save fitted model and provenance"]
    CAN --> HELD["Held-out response means, variances and counts"]
    SAVE --> PRED["Simulate held-out prediction and label budgets"]
    PRED --> SCORE["Repeated-response Brier and learning curves"]
    HELD --> SCORE
```

The diagram separates **features**, **training targets**, and **evaluation
outcomes**. Counts, outcome means, and variances are not runtime input features.
Held-out outcomes are used only for the designated acquisition/evaluation protocol,
not to fit the corresponding held-out model.

For each prediction-distinct canonical input \(q\), let \(n_q\) be its response
count, \(\bar y_q\) its native outcome mean, and \(N_{sd}\) the response count for
its subject–benchmark pair. With \(P\) training pairs:

\[
\omega_q=\frac{n_q}{|P|N_{sd}},\qquad
L=\sum_q\omega_q\left[\log(1+\exp(z_q))-\bar y_qz_q\right]
+\frac{\lambda}{2}\sum_g m_g\|w_g\|_2^2.
\]

Each pair has equal total training weight; repeated trials retain their relative
weight within the pair. The intercept is unpenalized. Feature blocks avoid
replicating long item representations across all subjects and trials.

Fractional judge scores remain fractional. A score 0.73 is not thresholded and
is not treated as evidence from 100 Bernoulli trials. Soft cross-entropy is an
expected-outcome modeling objective; it does not imply fractional scores have
the same observation noise as binary trials.

Aggregating identical-input outcomes to their mean preserves this training loss.
Evaluation must additionally retain their empirical variance:

\[
\operatorname{mean}_r(y_{qr}-p_q)^2
=\operatorname{Var}_r(y_{qr})+(\bar y_q-p_q)^2.
\]

Dropping that variance would understate repeated-response Brier loss.

The final selected fit used **73,143 canonical inputs, 136,282 response rows,
and 147 training pairs**, converging in 26 iterations. Evaluation uses 140
eligible pairs after the 80-item minimum. Training can include smaller pairs,
so the two pair counts intentionally differ.

Implementation: [canonical data](../src/benchsight/data.py),
[training objective](../src/benchsight/rasch.py), [metrics](../src/benchsight/metrics.py).

### 7. Model-selection and evaluation architecture

This is the architecture of the completed research procedure, not extra
computation performed for every production prediction.

```mermaid
flowchart TD
    PUBLIC["Public collections"] --> OUTER["Hold out benchmark D"]
    OUTER --> INNER["Inner benchmark-held-out validation on remaining domains"]
    INNER --> TUNE["320 scope / metadata / penalty / calibration / prior candidates"]
    TUNE --> ADAPT["30 shortlisted MAP versus posterior candidates"]
    ADAPT --> GATE["Check predeclared inner item-signal gate"]
    GATE --> PASS["Gate passes: retain lexical reference"]
    GATE --> SEM["Gate fails: lexical reference plus 80 semantic alternatives"]
    PASS --> LOCK["Persist selected configuration before outer evaluation"]
    SEM --> LOCK
    LOCK --> EVAL["Evaluate held-out D at all budgets and seeds"]
    LOCK --> ABL["Refit removals of retained feature groups"]
    EVAL --> REPORT["Outer results and diagnostic report"]
    ABL --> REPORT
    PUBLIC --> FINAL["Separate all-public selection using the same procedure"]
    FINAL --> EXPORT["Final refit, serialization and runtime verification"]
```

For an outer domain \(D\) and inner validation domain \(C\), training excludes
both. Where affine calibration is considered, training cross-fitting also
excludes the domain \(A\) used to generate each calibrator-training prediction.
This keeps the calibration target out of its generating fit.

The semantic gate asks whether inner budget-31 item gain over an item-blind
prediction averages at least 0.001 across benchmarks and is positive in at least
half. Failed gates trigger the semantic alternatives; this is not decided using
outer outcomes.

Evaluation uses seeds 0/1/2, budgets 0/1/3/7/15/31, and pair-equal Brier ALC with
budget weights 0.1/0.2/0.2/0.2/0.2/0.1. Eligible pairs are:
Multi-SWE-Bench 82, Real WebAgents 26, ResearchCodeBench 31, SWE-rebench 1.
There are 420 pair–seed curves, not 420 independent domains.

**Grouped ablations are refitted models**, not coefficients ranked by magnitude
and not weights simply zeroed at inference. Each retained feature group is removed
and the remaining head is fitted again. The matched results diagnose dependence
on a group; they were not used to silently select features after outer evaluation.

The public benchmarks have already informed our research. Proper nesting limits
within-procedure leakage but does not turn these repeatedly examined domains into
an untouched final test.

Protocol: [five-stage plan](reports/rasch_improvement_plan.md).
Implementation: [study orchestration](../src/benchsight/rasch_study.py),
[simulator](../src/benchsight/simulator.py), [diagnostics](../src/benchsight/diagnostics.py).

### 8. Where information is weak or absent

| Component | What is weak or absent | Evidence versus interpretation |
|---|---|---|
| Subject ability \(\theta_s\) | Metadata is incomplete; identity may be a shortcut rather than transferable skill | Removing identity improves all four outer domains. Shortcut learning is a plausible explanation, not a proven cause |
| Item difficulty \(b_i\) | Text-derived difficulty does not transfer consistently | Early no-metadata item AUC was about 0.496 on Multi-SWE-Bench and 0.422 on ResearchCodeBench; semantic-stage aggregate gain is tiny |
| Subject–item compatibility | No domain-specific ability vector or learned interaction | Architectural fact: the shared item-ordering equation above |
| Execution context | Hidden tests, full repository/environment state, tool behavior, and results of actually attempting tasks are not fully represented | Some harness/config fields exist; the predictor does not execute tasks or reconstruct their full environments |
| Long-item content | At most eight semantic windows and bounded structural text cues | Runtime handling of a long string does not prove its relevant content was captured |
| Online learning | One scalar offset, no learned item-specific update | Labels can fix average level but cannot repair an inverted difficulty ranking |
| Uncertainty | Point estimates; optional posterior covers only the offset | Missing coefficient, representation, and domain-shift uncertainty |
| Cross-domain evidence | Few domains, uneven pair counts, incomplete subject metadata | Aggregate gains depend strongly on Multi-SWE-Bench; SWE-rebench has one eligible pair |
| Acquisition | Random nested label prefixes, no learned query-selection policy | Experiments test prediction/adaptation, not optimized active acquisition |

These are different kinds of problem. Better optimization will not supply
missing context, and more features will not remove the scalar model's
shared-ranking constraint. Conversely, adding 2PL or dimensions does not prove
that the existing inputs contain transferable difficulty information.

### 9. What worked, and what did not

Lower Brier is better. These are **outer development results for selection
procedures**, not performance measured on the final model's training data.

| Procedure | ALC | Budget 0 | Budget 31 |
|---|---:|---:|---:|
| Beta item-blind control | 0.204758 | 0.267267 | 0.170219 |
| Tuned MAP stage | 0.190367 | 0.217267 | 0.170293 |
| Full procedure through semantic stage | 0.194398 | 0.228706 | 0.170589 |

The full procedure improves primary aggregate ALC over Beta by about 0.010361,
but does not outperform the simpler tuned-MAP stage in this outer comparison.
At budget 31 it is slightly worse than Beta. Adding stages did not guarantee
improvement, even though each stage used inner selection.

Full-procedure ALC gains over Beta by domain are +0.020426 on Multi-SWE-Bench,
+0.003238 on Real WebAgents, −0.009130 on ResearchCodeBench, and −0.025558 on
SWE-rebench. Equal-weighting the four benchmarks instead of pairs gives a mean
gain of **−0.002756**. This is why “the aggregate improved” is not the same as
“we solved generalization.”

The semantic stage improves over the adaptation stage by only about 0.000067
ALC. The final-public selection score **0.186558 is not an outer estimate**;
do not substitute it for 0.194398.

Engineering evidence is stronger than the evidence of broad predictive transfer:

- The completed study recorded 58 passing tests and a passing complete-artifact audit.
- 144 public/batch API checks agreed to a maximum error of about \(2.8\times10^{-17}\).
- The audit checked 24 independently fitted group-removal models and selection/export consistency.
- Runtime checks handled a real 155,658-character item and an unseen item/subject with a fresh semantic cache.
- Five of 1,995 unique candidate records were numerically invalid and excluded; no final-public candidate failed.

These checks establish execution, isolation, and reproducibility properties.
They do not establish that features recover true ability or difficulty.

Evidence: [study summary](../artifacts/results/rasch-v2/summary.md),
[verification](../artifacts/results/rasch-v2/verification.json),
[runtime verification](../artifacts/results/rasch-v2/runtime_verification.json),
[detailed research log](reports/competition_learning_log.md).

### 10. Code and artifact map

| Layer | Main location | Responsibility |
|---|---|---|
| Data | [data.py](../src/benchsight/data.py) | Canonical inputs, linked responses, collection handling |
| Features | [features.py](../src/benchsight/features.py) | Allowlists, grouped encoders, factored blocks |
| Semantics | [semantic.py](../src/benchsight/semantic.py) | Frozen encoder, windows, pooling, content cache |
| Predictor | [rasch.py](../src/benchsight/rasch.py) | Objective, fitting, scalar ability/difficulty, public prediction |
| Adaptation/calibration | [calibration.py](../src/benchsight/calibration.py) | Affine calibration, posterior prediction; MAP root is in rasch.py |
| Controls | [baselines.py](../src/benchsight/baselines.py) | Item-blind baselines and acquired-label matching |
| Evaluation | [simulator.py](../src/benchsight/simulator.py), [metrics.py](../src/benchsight/metrics.py) | Splits, acquisition trajectories, repeated-response scoring |
| Study | [rasch_study.py](../src/benchsight/rasch_study.py) | Nested selection, gates, cache, refitted ablations, final export |
| Diagnostics | [diagnostics.py](../src/benchsight/diagnostics.py) | Item-signal and calibration diagnostics |
| Generated evidence | [rasch-v2 results](../artifacts/results/rasch-v2/) | Manifests, selections, predictions, reports, final model |

Data revision: `2338e6afea4dd6336e42b7b7bf3f7858398f4e15`.
Final artifact SHA-256:
`4deff1add666a01a4e2f51762964289c2d888d4064a63f4453c2c627af6f0a29`.
The manifest also records source-file and collection hashes. Generated models,
caches, and results are ignored by Git, so their links refer to this local
workspace and may be absent from a fresh checkout.

<a id="v1"></a>
## V1 — earlier lexical feature Rasch

Historical reconstruction recorded 2026-09-22; not the current exported setting.

```mermaid
flowchart LR
    S["Subject identity / config / time"] --> A["Linear scalar ability"]
    I["Item words / characters / structure / metadata"] --> B["Linear scalar difficulty"]
    A --> Z["Intercept + ability - difficulty"]
    B --> Z
    L["Acquired labels"] --> D["MAP scalar pair offset"]
    Z --> P["Sigmoid prediction"]
    D --> P
```

The initial full feature model used seven groups: three subject groups and four
item groups. Item words and character n-grams used sparse TF–IDF; structure and
allowlisted metadata supplied additional signals. Group-removal refits tested
their contribution. Original defaults were L2 0.001, identity calibration,
MAP adaptation, and prior SD 1; training supported all native outcome collections.

V2 kept the same Rasch equation, while adding nested tuning, optional affine
calibration, optional posterior adaptation, a gated frozen-semantic representation,
and stronger auditing. The exported V2 model selects only some of those options.
In particular, “posterior implemented” does not mean “posterior selected.”

<a id="v0"></a>
## V0 — item-blind controls

Historical reconstruction recorded 2026-09-22. These remain useful controls.

```mermaid
flowchart LR
    TRAIN["Training data"] --> MU["Prior mean mu"]
    MU --> P["Beta-shrunk expected outcome"]
    KAP["Prior strength kappa = 4"] --> P
    LABEL["Acquired outcomes and count k"] --> P
    P --> ITEMS["Same prediction for every item in the pair"]
```

The Beta control uses:

\[
\hat p^{(k)}=\frac{\kappa\mu+\sum_{j=1}^{k}y_j}{\kappa+k}.
\]

It estimates the current success level without trying to identify which items
are hard. The broader baseline ladder also includes constants, global and
provider/family means, cross-benchmark subject information, empirical means, and
regularized-logit offsets.

This is a necessary control: if an elaborate item model cannot beat a calibrated
item-blind estimate after acquisition, its complexity is not yet useful for that
regime.

## Maintenance contract

When prediction, features, objectives, measurement handling, adaptation, or
validation topology changes:

1. Add a dated snapshot for material architecture changes and update the current
   pointer. Preserve prior diagrams rather than silently replacing them.
2. Mark changes as **proposed, implemented, evaluated, or selected/exported**.
   A planned branch must not look like a current execution path.
3. Update affected diagrams, equations, the glossary, and information gaps together.
   State what is observed, fixed, learned offline, or updated online.
4. Link code and saved evidence. Separate selection scores from held-out results,
   and engineering verification from predictive success.
5. Use the learning log for experiments and this file for architecture.
   Small factual corrections need not create a new version.

[Repository instructions](../AGENTS.md) ask future coding work to maintain this
log as part of architecture-changing tasks. This is a project workflow, not a
background monitor; no recurring job has been scheduled.
