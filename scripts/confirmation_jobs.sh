#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mapfile -t slugs < <(python3 -c 'import json; print("\n".join(json.load(open("data/confirmation_kernels.json"))))')
mode=${1:-status}
case "$mode" in
 push)
  git rev-parse --verify refs/tags/blind-confirmation-freeze >/dev/null
  git diff --quiet blind-confirmation-freeze -- data/confirmation_plan.json data/confirmation_kernels.json scripts/confirmation* scripts/worker.py legacy docs/CONFIRMATION_PROTOCOL.md "${slugs[@]/#/kaggle/}" || { echo 'Frozen inputs changed';exit 1; }
  failed=0; for slug in "${slugs[@]}"; do kaggle kernels push -p "kaggle/$slug" || failed=1; done; exit "$failed";;
 status|collect)
  for slug in "${slugs[@]}"; do
    id=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["id"])' "kaggle/$slug/kernel-metadata.json")
    if [[ $mode == status ]]; then kaggle kernels status "$id" || true
    else mkdir -p "results/confirmation/workers/$slug"; kaggle kernels output "$id" -p "results/confirmation/workers/$slug" || true; fi
  done
  [[ $mode != collect ]] || python3 scripts/confirmation_analyze.py;;
 *) echo 'Use push, status or collect'; exit 2;;
esac
