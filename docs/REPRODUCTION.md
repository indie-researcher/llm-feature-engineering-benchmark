# Reproduction

The experiment protocols, frozen plans, scientific Python modules, worker payloads, journals and reports are retained. The shell entry points below replay or review recorded evidence. They are not new training or leaderboard submissions.

## Replay

```bash
bash scripts/reproduce.sh discovery
bash scripts/reproduce.sh confirmation
bash scripts/reproduce.sh census-pilot
bash scripts/reproduce.sh mapping
bash scripts/reproduce.sh synthetic
bash scripts/reproduce.sh replication
bash scripts/reproduce.sh mechanism
bash scripts/reproduce.sh saturation
```

Use a disposable checkout: analyzers may regenerate reports. Some original inputs are local-only; install the dependencies specified by the stage protocols and obtain competition data through authorized sources. Exact dependency versions have not been independently locked.

## Review

```bash
bash scripts/audit.sh offline
bash scripts/audit.sh audit  # queries Kaggle scores
bash scripts/publication_review.sh
```

The full audit requires original local prediction files; the public checkout may not support every check.

## Historical execution

Operational launchers and repair scripts were consolidated out of the current tree. Original launchers remain in Git history, including the [pre-cleanup checkout](https://github.com/indie-researcher/llm-feature-engineering-benchmark/tree/88d9b8abf33c28cf15c77611597aa9ec34f1cb20). Original execution may require the author’s Kaggle access, local paths and hosted model versions. No historical commits or freeze tags were rewritten.
