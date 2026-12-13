#!/usr/bin/env bash
set -euo pipefail
# Same pinned release, in a fresh environment without the TwinQuant distribution.
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
tq_baseline_venv="${1:-$repo/.cache/sglang-0.5.23-official}"
tq_baseline_lock="${TWINQUANT_SGLANG_LOCK:-$repo/environments/sglang/requirements.lock}"
if [[ -e "$tq_baseline_venv" ]]; then
  echo "Baseline environment must be a new path: $tq_baseline_venv" >&2
  exit 1
fi
if [[ ! -f "$tq_baseline_lock" ]]; then
  echo "Missing baseline dependency lock: $tq_baseline_lock" >&2
  exit 1
fi
"${PYTHON:-python3.11}" -m venv "$tq_baseline_venv"
"$tq_baseline_venv/bin/python" -m pip install --require-hashes -r "$tq_baseline_lock"
env -u SGLANG_EXTERNAL_MODEL_PACKAGE -u SGLANG_PLUGINS -u PYTHONPATH \
  "$tq_baseline_venv/bin/python" -I "$repo/environments/sglang/verify_official.py" \
  --requirements "$tq_baseline_lock" \
  --output "$tq_baseline_venv/official-environment.json"
"$tq_baseline_venv/bin/python" -I -m pip freeze --all > "$tq_baseline_venv/installed.freeze.txt"
