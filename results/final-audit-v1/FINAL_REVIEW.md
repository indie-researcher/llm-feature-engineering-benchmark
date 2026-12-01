# Final project audit

Generated 2026-12-01T18:12:52.740066+00:00; Git f3a58178d4b07fffc3348cf83612ae701c34a57d

**Research expansion stopped. Publication requires manual review.**

## Saturation (held-out AUC contrasts)

| Dataset | L0 baseline | L3 baseline | L0 single advantage | L3 single advantage | L3 stack advantage | L3-L0 attenuation | Conditional interval |
|---|---:|---:|---:|---:|---:|---:|---|
| td | 0.962498 | 0.951425 | +0.001058 | -0.000174 | -0.000439 | -0.001232 | [-0.002621265506591536, 0.0003470275395666711] |
| avazu | 0.718445 | 0.720132 | -0.000240 | +0.000195 | -0.000148 | +0.000435 | None |
| ieee | 0.692999 | 0.860744 | +0.001701 | -0.000571 | -0.001019 | -0.002272 | [-0.003866523395703044, -0.0010092177728958567] |
| criteo | 0.636575 | 0.746533 | +0.000044 | +0.000022 | +0.000000 | -0.000021 | [-0.00015537463594377763, 8.072019029431095e-05] |

Actual fit count: 2870; recorded fit seconds: 8361.5. Excludes LLM inference and feature computation.

## Prediction diversity (validation single-feature fits)

| Dataset | Level | Candidates | Unique prediction hashes | Largest identical group | Exact baseline matches |
|---|---|---:|---:|---:|---:|
| td | L0 | 64 | 64 | 1 | 0 |
| td | L1 | 64 | 64 | 1 | 0 |
| td | L2 | 64 | 64 | 1 | 0 |
| td | L3 | 64 | 64 | 1 | 0 |
| avazu | L0 | 64 | 64 | 1 | 0 |
| avazu | L1 | 64 | 59 | 3 | 0 |
| avazu | L2 | 64 | 54 | 7 | 0 |
| avazu | L3 | 64 | 55 | 7 | 0 |
| ieee | L0 | 64 | 64 | 1 | 0 |
| ieee | L1 | 64 | 62 | 3 | 0 |
| ieee | L2 | 64 | 61 | 4 | 0 |
| ieee | L3 | 64 | 60 | 5 | 0 |
| criteo | L0 | 64 | 62 | 2 | 0 |
| criteo | L1 | 64 | 1 | 64 | 0 |
| criteo | L2 | 64 | 1 | 64 | 0 |
| criteo | L3 | 64 | 4 | 60 | 0 |

### Criteo utilization follow-up

Distinct candidate training columns: 61/64; constant columns: 0.

| Level | Column fraction | Single candidates used / tested | Candidate splits in 3-feature fit |
|---|---:|---:|---:|
| L1 | 0.85 | 0/3 | 0 |
| L1 | 1.00 | 0/3 | 0 |
| L2 | 0.85 | 0/3 | 0 |
| L2 | 1.00 | 0/3 | 0 |
| L3 | 0.85 | 0/3 | 0 |
| L3 | 1.00 | 0/3 | 0 |

Only three selected candidate features were tested for actual tree splits; all 64 were checked for training-column diversity. Validation-only follow-up, not a new held-out result. Retain the diversity flag for interpretation.

Identical prediction vectors cannot alone distinguish redundant columns from non-use by the fitted model. The optional diagnostic reports actual split counts with and without column subsampling.

## Engineering outcomes (positive improvement = better)

| Dataset | Metric | Selected | Validation improvement | Holdout improvement | Private baseline | Private selected | Private improvement |
|---|---|---|---:|---:|---:|---:|---:|
| td | auc | baseline | +0.000000 | +0.000000 | 0.97884 | 0.97884 | n/a |
| avazu | logloss | baseline | -0.000000 | -0.000000 | 0.39473 | 0.39473 | n/a |
| ieee | auc | consensus | +0.002508 | -0.002315 | 0.905254 | 0.902333 | -0.002921 |
| criteo | logloss | baseline | -0.000000 | -0.000000 | 0.46934 | 0.46934 | n/a |

Identical files are not separate submissions. Unsubmitted candidates have unknown leaderboard performance.

## Claim ledger

| Hypothesis | Assessment | Evidence | Limitation |
|---|---|---|---|
| Individual LLM selection beats structure-matched random | Supported in TalkingData | Nov7 selected-single AUC advantage +0.000418; 11/12 paired groups; Spearman 0.516 | Shared features and data; selected subset; within-day retraining, not independent tasks. |
| Individual advantage translates into stacks | Not supported on TalkingData | Nov7 stack advantage -0.000182; 3/12 wins | Top-ranked stacks, not all adaptive search methods. |
| Cross-model pooling improves stacks | Suggestive | Nov7 mixed minus within +0.000235 | Four fixed mixtures, dependent pools. |
| Semantic names improve blind discovery | Supported on DEV census only | Hit-rate difference +0.103; descriptive interval [0.05166666666666666, 0.15666666666666668] | Two fixed models, one census, repeated semantic proposals; no deployment gain implied. |
| Semantic effect generalizes | Inconclusive | Synthetic task mean +0.025; descriptive interval [-0.012499999999999999, 0.058333333333333334] | Eight synthetic tasks, not population-level evidence. |
| Richer baselines attenuate individual advantage | Mixed; supported most clearly on IEEE | See all four paired contrasts in saturation table. | TD baseline AUC falls; Avazu attenuation reverses; Criteo effect near zero; conditional bootstrap, not independent significance. |
| Consensus is universally superior | Not established | Consensus outcomes and comparison with random vary; IEEE selected consensus lost on private leaderboard. | Engineering uses adapted features and different baselines; baseline-selected tasks do not test candidate leaderboard counterfactuals. |
| LLM improves practical leaderboard performance | Evaluate actual scored pairs only | See engineering score table. | No causal attribution to LLM if selected arm combines sources. No comparison for unsubmitted alternatives. |

## Automated checks

| Check | Status | Detail |
|---|---|---|
| discovery completeness | PASS | Expected analysis fields (not an execution manifest) |
| confirmation completeness | PASS | {'full_done': 114, 'full_expected': 114, 'proxy_done': 176, 'proxy_expected': 176, 'missing_full': [], 'missing_proxy': []} |
| pilot completeness | PASS | complete |
| mapping completeness | PASS | complete |
| synthetic completeness | PASS | complete |
| replication completeness | PASS | complete |
| mechanism completeness | PASS | complete |
| saturation completeness | PASS | complete |
| confirmation plan/report match | PASS | data/confirmation_plan.json |
| replication plan/report match | PASS | benchmarks/night-replication-v1/plan.json |
| mechanism plan/report match | PASS | benchmarks/mechanism-v1/plan.json |
| saturation plan/report match | PASS | benchmarks/saturation-v1/plan.json |
| benchmarks/night-replication-v1 manifest | PASS | 22 current files match |
| benchmarks/mechanism-v1 manifest | PASS | 21 current files match |
| benchmarks/saturation-v1 manifest | PASS | 23 current files match |
| benchmarks/td-submission-v1 manifest | PASS | 14 current files match |
| benchmarks/transfer-submission-v1 manifest | PASS | 14 current files match |
| census-pilot-v1 protocol hashes | PASS | [] |
| census-mapping-v2 protocol hashes | PASS | [] |
| blind-confirmation-freeze frozen plan | PASS | data/confirmation_plan.json |
| mechanism-v1-freeze frozen plan | PASS | benchmarks/mechanism-v1/plan.json |
| saturation-v1-freeze frozen plan | PASS | benchmarks/saturation-v1/plan.json |
| td chronological split | PASS | Nov8 08-12 / 12-14 / 14-16; previously inspected day |
| td recorded seed/selection audit | PASS | {'sealed_before_test': True, 'exact_baseline_overlap': 0, 'all_baseline_seed_predictions_differ': True, 'test_blocks': 12, 'bootstrap_draws': 500} |
| td journal seal/references | PASS | 1627 records, 720 fits |
| td validation selection replay | PASS | Reconstructed all top-3 selections from original fit records |
| avazu chronological split | PASS | Oct21-25 / 26-27 / 28-30; previously inspected |
| avazu recorded seed/selection audit | PASS | {'sealed_before_test': True, 'exact_baseline_overlap': 0, 'all_baseline_seed_predictions_differ': True, 'test_blocks': 3, 'bootstrap_draws': 0} |
| avazu journal seal/references | PASS | 1611 records, 704 fits |
| avazu validation selection replay | PASS | Reconstructed all top-3 selections from original fit records |
| ieee chronological split | PASS | chronological 60/20/20 days; previously inspected |
| ieee recorded seed/selection audit | PASS | {'sealed_before_test': True, 'exact_baseline_overlap': 0, 'all_baseline_seed_predictions_differ': True, 'test_blocks': 7, 'bootstrap_draws': 500} |
| ieee journal seal/references | PASS | 1615 records, 708 fits |
| ieee validation selection replay | PASS | Reconstructed all top-3 selections from original fit records |
| criteo chronological split | PASS | chronological row order 60/20/20; no timestamps, 10 equal ordinal test blocks; new to this project if not previously inspected |
| criteo recorded seed/selection audit | PASS | {'sealed_before_test': True, 'exact_baseline_overlap': 0, 'all_baseline_seed_predictions_differ': True, 'test_blocks': 10, 'bootstrap_draws': 500} |
| criteo journal seal/references | PASS | 1645 records, 738 fits |
| criteo validation selection replay | PASS | Reconstructed all top-3 selections from original fit records |
| Criteo L1-L3 prediction diversity | REVIEW | Flag if fewer than half of 64 candidates produce distinct validation predictions; heuristic diagnostic only. |
| Criteo model utilization diagnostic | PASS | Optional validation-only follow-up: diagnose-criteo, diagnostic-collect; otherwise explicitly leave mechanism unresolved |
| td submission manifest and selection | PASS | baseline |
| td leaderboard evidence | PASS | live |
| avazu submission manifest and selection | PASS | baseline |
| avazu leaderboard evidence | PASS | live |
| ieee submission manifest and selection | PASS | consensus |
| ieee leaderboard evidence | PASS | live |
| criteo submission manifest and selection | PASS | baseline |
| criteo leaderboard evidence | PASS | live |

## Manual closure checklist

- [ ] **Leakage review:** Trace target exclusion, time windows, label-independent sampling, per-fold encodings; historical full-window counts/next gaps are transductive; TD engineering uses unlabeled supplementary rows. Check target-derived raw IEEE fields and competition rules.
- [ ] **Criteo source provenance:** Verify training mirror and row order against publisher or disclose uncertainty; original test checksum does not authenticate training order.
- [ ] **Methodological comparability:** Document changing grammars, proxies, baseline feature widths vs actual AUC, repeated holdouts, sampled streams, feature budgets and model versions. No universal model rank or reasoning-effort claim.
- [ ] **Cost and statistics:** Record fit seconds separately from unobserved LLM token cost, feature computation and queue time. No pooled p-values or independence claims.
- [ ] **Literature review:** Compare prior automated feature engineering and LLM search studies; establish novelty without claiming first-ever.
- [ ] **Release hygiene:** Review tracked paths for credentials, raw competition datasets, predictions, restricted data and private identifiers. Add license and reproducibility instructions; retain failure/repair notes.
- [ ] **Editorial review:** Review figures/tables and final claims; update README only after the above; commit evidence and tag release manually.

## Approved scope for draft conclusion

LLM-proposed features can outperform structure-matched random candidates individually in some settings. This does not reliably translate into better stacks or stronger competition models. Baseline richness is a plausible moderator, not a universal or established causal mechanism.
