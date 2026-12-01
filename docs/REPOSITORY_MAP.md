# Repository map

The experiment paths are intentionally stable so that frozen manifests, tags and historical reports remain valid.

| Path | Purpose |
|---|---|
| `benchmarks/` | Stage protocols, plans, model tasks and analysis code |
| `scripts/` | Discovery and confirmation implementation |
| `kaggle/` | Frozen worker payloads and kernel metadata |
| `data/` | Proposal specifications and experiment manifests, not raw competition datasets |
| `reference/`, `legacy/` | Historical census and provenance |
| `results/` | Reports, parsed LLM proposals, fit journals and publication evidence |
| `figures/readme/` | Canonical README visualizations |
| `docs/` | Research protocols and navigation |
| `run_*.sh`, `repair_*.sh` | Reproduction entrypoints and historical repair procedures |

Start with [the README](../README.md), then [the final audit](../results/final-audit-v1/FINAL_REVIEW.md) and [reproduction notes](../results/publication-review-v1/REPRODUCIBILITY.md).

Raw competition data, prediction CSVs, model dumps, caches, execution logs and provider run metadata are local-only. A full local audit requires the original submission files. Parsed proposal JSON and fit journals are retained to support replay. Some historical launchers assume the author's original local directory; inspect their configuration before running. Do not launch new jobs merely to browse the evidence.
