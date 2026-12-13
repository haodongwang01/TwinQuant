#!/usr/bin/env bash
set -euo pipefail
# Separate dependency candidate for a driver exposing CUDA API 13.0.
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
tq_candidate="${1:-$repo/.cache/sglang-0.5.23-cu130}"
if [[ -e "$tq_candidate" ]]; then
  echo "Candidate requires a fresh environment: $tq_candidate" >&2
  exit 1
fi
TWINQUANT_SGLANG_LOCK="$repo/environments/sglang/requirements-cu130.lock" \
  bash "$repo/environments/sglang/install.sh" "$tq_candidate"
"$tq_candidate/bin/python" -m pip check
