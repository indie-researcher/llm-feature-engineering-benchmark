# Publication evidence summary

**Proposed title:** When Better Features Fail to Build Better Models: A Stress Test of LLM-Guided Feature Engineering

**Main conclusion:** Within the tested grammar and fixed proposal pools, LLMs sometimes outperform structure-matched random search in individual feature selection. The advantage does not consistently survive joint fitting, richer feature sets or practical selection gates. This is not a claim that LLMs universally fail at feature engineering.

## Controlled experiment: saturation

Positive contrasts favor LLM over structure-matched random search. L0/L3 individual scores use the fixed L0-selected top three; L3 stack is reranked. Intervals are conditional block-bootstrap intervals for the attenuation contrast, not independent task-level confidence intervals.

| Dataset | L0 baseline AUC | L3 baseline AUC | L0 single | L3 single | L3 stack | L3-L0 | Conditional interval |
| --- | --- | --- | --- | --- | --- | --- | --- |
| TalkingData | 0.962498 | 0.951425 | +0.001058 | -0.000174 | -0.000439 | -0.001232 | [-0.002621265506591536, 0.0003470275395666711] |
| Avazu | 0.718445 | 0.720132 | -0.000240 | +0.000195 | -0.000148 | +0.000435 | None |
| IEEE-CIS | 0.692999 | 0.860744 | +0.001701 | -0.000571 | -0.001019 | -0.002272 | [-0.003866523395703044, -0.0010092177728958567] |
| Criteo | 0.636575 | 0.746533 | +0.000044 | +0.000022 | +0.000000 | -0.000021 | [-0.00015537463594377763, 8.072019029431095e-05] |

2,870 saturation fits, 8,361.5 recorded fit seconds (2.32 summed fit hours). This excludes feature computation, data transfer, LLM inference and queue time. Not a dollar-cost or speedup claim.

## Hypothesis ledger

| Hypothesis | Verdict | Evidence | Limitation |
| --- | --- | --- | --- |
| Individual LLM selection beats structure-matched random | Supported in TalkingData | Nov7 selected-single AUC advantage +0.000418; 11/12 paired groups; Spearman 0.516 | Shared features and data; selected subset; within-day retraining, not independent tasks. |
| Individual advantage translates into stacks | Not supported on TalkingData | Nov7 stack advantage -0.000182; 3/12 wins | Top-ranked stacks, not all adaptive search methods. |
| Cross-model pooling improves stacks | Suggestive | Nov7 mixed minus within +0.000235 | Four fixed mixtures, dependent pools. |
| Semantic names improve blind discovery | Supported on DEV census only | Hit-rate difference +0.103; descriptive interval [0.05166666666666666, 0.15666666666666668] | Two fixed models, one census, repeated semantic proposals; no deployment gain implied. |
| Semantic effect generalizes | Inconclusive | Synthetic task mean +0.025; descriptive interval [-0.012499999999999999, 0.058333333333333334] | Eight synthetic tasks, not population-level evidence. |
| Richer baselines attenuate individual advantage | Mixed; supported most clearly on IEEE | See all four paired contrasts in saturation table. | TD baseline AUC falls; Avazu attenuation reverses; Criteo effect near zero; conditional bootstrap, not independent significance. |
| Consensus is universally superior | Not established | Consensus outcomes and comparison with random vary; IEEE selected consensus lost on private leaderboard. | Engineering uses adapted features and different baselines; baseline-selected tasks do not test candidate leaderboard counterfactuals. |
| LLM improves practical leaderboard performance | Evaluate actual scored pairs only | See engineering score table. | No causal attribution to LLM if selected arm combines sources. No comparison for unsubmitted alternatives. |

## Engineering evaluation (separate from controlled research)

| Dataset | Metric | Selected | Baseline public | Baseline private | Selected private | Private improvement |
| --- | --- | --- | --- | --- | --- | --- |
| TalkingData | auc | baseline | 0.97703 | 0.97884 | not separately submitted | n/a |
| Avazu | logloss | baseline | 0.39666 | 0.39473 | not separately submitted | n/a |
| IEEE-CIS | auc | consensus | 0.924333 | 0.905254 | 0.902333 | -0.002921 |
| Criteo | logloss | baseline | 0.46960 | 0.46934 | not separately submitted | n/a |

Private improvement is signed so positive is better. Baseline-only submissions do not establish how unsubmitted alternatives would score. IEEE consensus is not necessarily a pure LLM arm.

### Best alternative on validation, before the selection gate

| Dataset | Best alternative | Validation gain | Final selection |
| --- | --- | --- | --- |
| TalkingData | census | +0.000060 | baseline |
| Avazu | consensus | +0.000017 | baseline |
| IEEE-CIS | consensus | +0.002508 | consensus |
| Criteo | best_two_union | -0.000050 | baseline |

This distinguishes a subthreshold positive validation result from a genuinely negative one. Do not infer the best alternative's private score.

## Interpretation of Criteo

61/64 candidate columns were distinct; no columns were constant. Three tested candidates produced zero splits individually or jointly at L1-L3, with feature_fraction 0.85 and 1.0. At fraction 1.0 the tested candidates reproduce baseline predictions. With subsampling enabled, unused columns can still change baseline feature sampling and hence predictions. The diagnostic is validation-only; it does not demonstrate that all 64 candidates are irrelevant.

## Statistical scope

Eight proposal groups and four datasets do not provide thousands of independent replications. Reused pools and holdouts, different task families, conditional uncertainty and limited grammar prevent general population-level inference. L3 is richer in columns but not always stronger in AUC (especially TalkingData). IEEE provides the clearest attenuation evidence; Avazu reverses the pattern and Criteo is near zero. No equivalence or causal mechanism is established.
