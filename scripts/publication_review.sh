#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
# Regenerate publication artifacts from the local audit, without new fits.
exec python3 scripts/release/publication_review.py
