# Beyond the Hype: Stress-Testing LLM-Guided Feature Engineering

### A stress test of LLM-guided feature engineering

Can frontier language models discover useful tabular features without seeing the data, labels or validation scores? And does finding better individual features actually lead to a better model?

**The answer to the first question was sometimes yes. The answer to the second was much less encouraging.**

![TalkingData: LLM proposals beat matched random search in 11 of 12 paired groups for individual features, but only 3 of 12 for feature stacks.](figures/readme/individual_vs_stack.svg)

*TalkingData, Nov 7 confirmation. Individual scores are averaged over selected features fitted separately with the baseline; stacks are jointly fitted. Paired groups share data and proposal pools and are not independent datasets.*

| Research scope | |
|---|---:|
| Real-world competition datasets | **4** |
| Initial blind proposals | **720** |
| Synthetic transfer tasks | **8** |
| Fits in the final baseline-expansion study alone | **2,870** |

**[Results](#what-we-found) · [Experimental design](#experimental-design) · [Leaderboard results](#from-research-to-competition) · [Reproduce](#reproduce)**

## What we found

### 1. Better individual features did not guarantee better feature sets

On the initially unopened Nov 7 TalkingData window, LLM-selected individual features beat structure-matched random proposals by **+0.000418 AUC** on average (11/12 paired groups). When the selected features were fitted together, the contrast reversed to **-0.000182 AUC** (3/12 groups).

This is a failure of the individual-feature advantage to translate into joint performance in this experiment, not evidence that every LLM feature-search strategy fails. Mixed-model pools showed a small positive contrast against within-model pools (+0.000235 AUC), but the dependent pools make this suggestive rather than conclusive.

[Confirmation results](results/confirmation/report.json)

### 2. Baseline richness matters, but not uniformly

![Held-out AUC contrasts for fixed individual features at L0 and L3 and reranked stacks at L3 across four datasets.](figures/readme/feature_vs_stack.svg)

In the final study, identical fixed proposal pools were evaluated against four nested baseline feature sets. Positive values below favor LLM proposals over structure-matched random proposals.

| Dataset | L0 single ΔAUC | L3 single ΔAUC | L3 stack ΔAUC |
|---|---:|---:|---:|
| TalkingData | +0.001058 | -0.000174 | -0.000439 |
| Avazu | -0.000240 | +0.000195 | -0.000148 |
| IEEE-CIS | +0.001701 | -0.000571 | -0.001019 |
| Criteo | +0.000044 | +0.000022 | 0.000000 |

L0 and L3 singles use the same L0-validation-selected top three features; L3 stacks are reranked on L3 validation data.

![Change in the fixed-single LLM advantage from L0 to L3, with conditional block-bootstrap intervals where available.](figures/readme/attenuation.svg)

IEEE-CIS provides the clearest attenuation result: **-0.002272 AUC** in the L3-minus-L0 contrast (conditional 95% block-bootstrap interval: -0.003867 to -0.001009). Its baseline AUC increased from 0.6930 to 0.8607.

TalkingData's richer baseline actually reduced held-out AUC; Avazu reversed the attenuation pattern, and Criteo was near zero. Baseline richness is therefore a plausible moderator, not a universal or established causal explanation. Avazu has only three held-out day blocks, so no interval was reported.

[Baseline-expansion protocol](benchmarks/saturation-v1/plan.json) · [Full results](results/saturation-v1/report.json)

### 3. Semantics helped in a fixed census, but transfer remains uncertain

A controlled name-mapping experiment on the TalkingData development census found that semantic identifiers increased the top-feature hit rate by **10.3 percentage points** versus renamed blind identifiers (descriptive interval: +5.2 to +15.7 points). Renaming anonymous identifiers alone had little observed effect (-1.0 point).

Across eight synthetic tasks, the semantic-minus-blind mean was +2.5 points (descriptive interval: -1.25 to +5.83 points). Both tested models also returned identical semantic proposal sets across the ten name-mapping blocks. These findings do not establish a general semantic advantage or rule out benchmark familiarity.

[Name-mapping results](results/census-mapping-v2/report.json) · [Synthetic transfer](results/synthetic-transfer-v1/report.json)

### 4. A null result can be caused by feature non-use

On Criteo, 61 of 64 candidate training columns were distinct, with none constant. Yet validation predictions were identical across all 64 single-feature fits at L1 and L2, and only four distinct prediction vectors appeared at L3.

A targeted validation-only follow-up tested three selected candidates individually and jointly. None was used in a tree split at L1-L3, with either 0.85 or 1.0 column subsampling. With column subsampling disabled, adding those candidates reproduced the baseline predictions exactly. With subsampling enabled, unused columns can still alter which baseline columns are sampled.

This supports model non-utilization for those three candidates under the tested setup. It does not establish that all 64 candidates lack signal.

[Utilization diagnostic](results/final-audit-v1/diagnostic/criteo_utilization.json)

## Experimental design

The project distinguishes **proposal quality**, **joint feature utility** and **end-to-end predictive performance**. These are different objectives.

```mermaid
flowchart LR
    A[Blind identifiers and fixed grammar] --> B[LLM proposal pools]
    A --> C[Structure-matched random pools]
    B --> D[Canonicalize and evaluate]
    C --> D
    D --> E[Validation-only selection]
    E --> F[Held-out single-feature fits]
    E --> G[Held-out joint stacks]
    F --> H[Compare baseline levels]
    G --> H
    H --> I[Report effects and limitations]
```

*Conceptual overview of the controlled pipeline. Earlier stages used different feature grammars and evaluation protocols; the competition-engineering track was separate.*

- **Blind discovery:** four hosted model families, three runs of 60 proposals each, with anonymized categorical identifiers. Candidate generation is separated from model-based evaluation.
- **Controls:** structure-matched random proposals preserve operation and key structure as specified in each protocol; later studies also include heuristic controls. They are not equivalent to unrestricted random search over all possible programs.
- **Replication:** selected individual features and stacks were evaluated on another TalkingData day with within-day retraining. Later cross-dataset tests transferred fixed proposal structures to other datasets.
- **Baseline ladder:** L0 restricted raw inputs; L1 broader raw inputs; L2 added common prior aggregations; L3 added richer frequency and temporal features where available. Later counts and distinct counts use strictly earlier events in sampled streams, excluding same-time ties.
- **Selection:** the final study sealed validation selections before test scoring, replayed top-three selection from fit journals, and audited seed-dependent predictions. Previously inspected holdouts remain exploratory.

| Stage | Evidence |
|---|---|
| Blind discovery | [Results](results/report.json) |
| TalkingData confirmation | [Results](results/confirmation/report.json) |
| Census pilot and name mapping | [Pilot](results/census-pilot-v1/report.json) · [Mapping](results/census-mapping-v2/report.json) |
| Synthetic transfer | [Results](results/synthetic-transfer-v1/report.json) |
| Cross-dataset replication | [Results](results/night-replication-v1/report.json) |
| Mechanism and baseline expansion | [Mechanism](results/mechanism-v1/report.json) · [Saturation](results/saturation-v1/report.json) |
| Final audit | [Review](results/final-audit-v1/FINAL_REVIEW.md) · [Machine-readable evidence](results/final-audit-v1/audit.json) |

## From research to competition

A separate engineering track tested whether research-derived alternatives could improve conventional LightGBM baselines. Selection used validation metrics and a materiality gate, not leaderboard feedback.

| Competition | Metric | Baseline private | Selected strategy | Selected private |
|---|---|---:|---|---:|
| TalkingData | AUC ↑ | 0.97884 | Baseline | Same submission |
| Avazu | Log loss ↓ | 0.39473 | Baseline | Same submission |
| IEEE-CIS | AUC ↑ | 0.905254 | Consensus | 0.902333 |
| Criteo | Log loss ↓ | 0.46934 | Baseline | Same submission |

The IEEE consensus arm improved validation AUC by +0.002508, then lost -0.002315 on the local holdout and -0.002921 on the private leaderboard. The other three competitions retained their baseline: the best TalkingData and Avazu alternatives improved validation only marginally, while Criteo's best alternative was worse.

**No competition improvement was demonstrated by the selected research-derived strategies.** Only IEEE had a separately scored alternative; the other candidates' private leaderboard results are unknown. The consensus arm combines sources and is not a pure LLM comparison. No leaderboard ranking or state-of-the-art claim is made.

## What this means in practice

A promising candidate generator is not automatically a promising model-building strategy. Marginal feature usefulness, conditional contribution given existing features, and robustness to temporal shift need separate evaluation. For practitioners, the practical recommendation is to benchmark LLM proposals against simple structured search, evaluate them jointly against realistic baselines, and require validation evidence before adopting them.

## Scope and limitations

- Four real datasets and eight synthetic tasks are not a representative sample of all tabular problems. Reused data, proposal groups and features are dependent; thousands of fits do not imply thousands of independent experiments.
- Historical full-window counts and next-event gaps are transductive; they are not online predictors. Feature semantics changed across phases. Later sampled-stream features do not reconstruct complete production histories. The IEEE raw engineered fields' point-in-time availability is not independently established.
- Criteo uses ordered-row splits because timestamps are absent; training mirror equivalence and original chronological ordering are not independently verified. Its test checksum does not authenticate training data.
- The strongest evidence is tied to specific models, prompts, restricted grammars, fixed proposal pools, LightGBM configurations and data splits. Adaptive LLM program search is not ruled out; hosted reasoning effort was not controlled.
- The baseline-expansion study recorded 8,361.5 summed fit seconds (2.32 hours), excluding LLM inference, feature computation, data transfer and queues. There is no end-to-end cost or speedup claim.
- The final automated audit returned 47 passes, zero blockers and one retained Criteo diagnostic flag. Source snapshots matched 37/37 recorded hashes; these checks do not certify leakage-free code, source provenance or publication permissions.

This is an empirical stress test, not a claim of universal LLM failure, statistical equivalence or first-ever discovery.

## Reproduce

[Local replay and historical execution guide](docs/REPRODUCTION.md).
[Repository map](docs/REPOSITORY_MAP.md) explains the file layout and local-only artifacts.

The frozen proposal pools, protocols, reports and journals are the basis for downstream replay. Obtain competition data through authorized sources; original hosted model outputs may not be reproducible bit-for-bit.

```bash
# From the project root, with the frozen outputs available:
bash scripts/audit.sh audit
bash scripts/publication_review.sh
```

These commands regenerate audit and publication artifacts without new training or submissions. The audit queries Kaggle scores and requires the original local submission artifacts for its full integrity checks. Raw competition data and prediction CSVs should not be redistributed; a public checkout alone may therefore not support every audit check. No exact dependency lock has been independently verified.

- [Reproducibility instructions](results/publication-review-v1/REPRODUCIBILITY.md)
- [Evidence summary](results/publication-review-v1/EVIDENCE_SUMMARY.md)
- [Leakage and provenance review](results/publication-review-v1/LEAKAGE_AND_PROVENANCE.md)
- [Related work and positioning](results/publication-review-v1/RELATED_WORK.md)
- [Frozen source checksums](results/publication-review-v1/source_verification.json)

Related research includes ExploreKit, OpenFE, CAAFE, FeatLLM and LLM-FE. These are contextual references, not methods compared head-to-head in this study. The linked literature review is preliminary, not systematic.

## Research process

Independent research orchestrated by the author with AI-assisted implementation, proposal generation, analysis and documentation. The author directed experimental decisions and reviewed intermediate findings. The experimental search was stopped after the final audit and diagnostic, rather than extended to seek positive leaderboard results.

**Status:** experimental phase complete (December 1, 2026). Manual source/provenance and release-permission review remain separate from the automated audit.
