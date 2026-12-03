#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
# Offline uses cached scores; audit explicitly queries Kaggle scores.
case "${1:-offline}" in
  offline|audit) exec python3 scripts/release/audit.py "${1:-offline}" ;;
  *) echo "Usage: $0 [offline|audit]" >&2; exit 2 ;;
esac
