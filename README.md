# Blind Feature Discovery
Independent continuation of AutoFeature Mini-Lab. Start with `python3 scripts/audit.py`. Review `results/audit_summary.json` and `docs/PROTOCOL_DRAFT.md`; no training is executed by the bootstrap. The legacy runner is a provenance snapshot, not a command to launch unchanged (it reruns the census).

<!-- mechanism-v1:start -->
## Evidence ledger and mechanism follow-up

Results below compare LLM candidate pools with equal-size structure-matched random pools. Effects are descriptive held-out AUC differences, not independent repeated experiments.

| Dataset | Top-ranked stack advantage | MMR stack advantage |
|---|---:|---:|
| td-dev | -0.000313 | -0.000386 |
| td-nov7 | -0.000157 | -0.000188 |
| avazu | +0.000237 | +0.000224 |
| ieee | +0.001481 | +0.000728 |

Correlation-based redundancy reduction did not recover the relative LLM advantage. The transfer experiment used restricted schemas, and its baselines were not competitive leaderboard models. Both TalkingData days and the IEEE test fold are previously inspected. The synthetic experiments establish no general causal mechanism.

Next protocol: [baseline saturation and conditional utility](benchmarks/mechanism-v1/PROTOCOL.md).

Status: planned; no outcomes yet.
<!-- mechanism-v1:end -->

<!-- saturation-v1:start -->
## Baseline saturation: evidence and confirmation

The mechanism experiment reduced the individual-feature advantage under richer baselines. This is descriptive evidence, not proof of a universal mechanism. The earlier conditional selection method used extra fits; earlier two-seed results were identical.

| Dataset | Weak individual advantage (validation) | Rich individual advantage (validation) | Rich conditional stack advantage (test) |
|---|---:|---:|---:|
| td-dev | +0.000563 | +0.000010 | -0.000000 |
| td-nov7 | +0.000467 | +0.000039 | +0.000057 |
| avazu | -0.000039 | -0.000050 | +0.000717 |
| ieee | +0.001380 | -0.000021 | +0.000358 |

See [frozen protocol](benchmarks/saturation-v1/PROTOCOL.md). The follow-up excludes exact baseline duplicates, uses strictly prior-event statistics, tests four nested baselines and records conditional temporal-block uncertainty and CPU fit costs. Criteo is the only new dataset; other periods were previously inspected. No claims of independent tasks, dollar superiority or leaderboard competitiveness.

Status: frozen protocol, results pending.
<!-- saturation-v1:end -->
