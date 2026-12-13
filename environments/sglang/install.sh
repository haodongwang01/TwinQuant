#!/usr/bin/env bash
set -euo pipefail
# Usage: PYTHON=/path/to/python3.11 bash environments/sglang/install.sh [VENV]
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
tq_venv="${1:-$repo/.cache/sglang-0.5.23}"
tq_lock="${TWINQUANT_SGLANG_LOCK:-$repo/environments/sglang/requirements.lock}"
"${PYTHON:-python3.11}" -m venv "$tq_venv"
"$tq_venv/bin/python" -m pip install --require-hashes -r "$tq_lock"
# Runtime dependencies come from the independent lock; training/eval extras must
# not force native Torch/Transformers/dependency versions into this environment.
"$tq_venv/bin/python" -m pip install --no-deps -e "$repo/environments/sglang"
"$tq_venv/bin/python" -m pip freeze --all > "$tq_venv/installed.freeze.txt"
"$tq_venv/bin/python" -c 'from twinquant.integrations.sglang.compat import check_runtime; check_runtime()'
