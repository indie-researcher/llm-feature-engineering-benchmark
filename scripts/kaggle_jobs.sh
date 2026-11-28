#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mapfile -t slugs < <(python3 -c 'import json;print("\n".join(json.load(open("data/kernels.json"))))')
mode="${1:-status}"
case "$mode" in
 push)
  git rev-parse --verify refs/tags/expanded-discovery-freeze >/dev/null
  git diff --quiet expanded-discovery-freeze -- data scripts docs legacy reference kaggle || { echo 'Frozen files changed'; exit 1; }
  git diff --cached --quiet expanded-discovery-freeze -- data scripts docs legacy reference kaggle || { echo 'Staged frozen files changed'; exit 1; }
  failed=0
  for slug in "${slugs[@]}"; do kaggle kernels push -p "kaggle/$slug" || failed=1; done
  exit "$failed";;
 status|collect)
  for slug in "${slugs[@]}"; do
    id=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["id"])' "kaggle/$slug/kernel-metadata.json")
    if [[ $mode == status ]]; then kaggle kernels status "$id" || true; else mkdir -p "results/workers/$slug"; kaggle kernels output "$id" -p "results/workers/$slug" || true; fi
  done
  [[ $mode != collect ]] || python3 scripts/analyze.py;;
 *) echo 'Use push, status or collect';exit 2;;
esac

