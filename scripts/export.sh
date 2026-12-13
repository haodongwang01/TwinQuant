#!/usr/bin/env bash
# Export a completed training run. GPU IDs are physical, as in the training scripts.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/_common.sh"

RUN_ROOT="${RUN_ROOT:-}"
GPUS="${GPUS:-}"
PRINT_CONFIG="${PRINT_CONFIG:-false}"

value_arg run-root "$RUN_ROOT"
value_arg gpus "$GPUS"
bool_arg print-config "$PRINT_CONFIG"
exec "$run_python" export.py "${args[@]}" "$@"
