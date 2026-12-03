#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
# Replay recorded evidence; no new model fits or submissions.
case "${1:-}" in
  discovery) exec python3 scripts/analyze.py ;;
  confirmation) exec python3 scripts/confirmation_analyze.py ;;
  census-pilot) exec python3 benchmarks/census-pilot-v1/analyze.py ;;
  mapping) exec python3 benchmarks/census-mapping-v2/analyze.py ;;
  synthetic) exec python3 benchmarks/synthetic-transfer-v1/evaluate.py analyze ;;
  replication) exec python3 benchmarks/night-replication-v1/analyze.py ;;
  mechanism) exec python3 benchmarks/mechanism-v1/analyze.py ;;
  saturation) exec python3 benchmarks/saturation-v1/analyze.py ;;
  *) echo "Usage: $0 {discovery|confirmation|census-pilot|mapping|synthetic|replication|mechanism|saturation}" >&2; exit 2 ;;
esac
