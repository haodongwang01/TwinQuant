#!/usr/bin/env bash
# Shared safe argv construction. No eval, interpolation into command strings, or model imports.
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$project_root"
if [[ -n "${PYTHON:-}" ]]; then
  run_python="$PYTHON"
elif [[ -x /mnt/conda-store/envs/twinquant/bin/python ]]; then
  run_python=/mnt/conda-store/envs/twinquant/bin/python
elif [[ -x "$project_root/.cache/eval-cu130/bin/python" ]]; then
  run_python="$project_root/.cache/eval-cu130/bin/python"
else
  run_python=python
fi
args=()
value_arg() { if [[ -n "$2" ]]; then args+=("--$1" "$2"); fi; }
bool_arg() {
  case "$2" in
    true|1) args+=("--$1");;
    false|0) args+=("--no-$1");;
    *) echo "$1 must be true/false or 1/0" >&2; exit 2;;
  esac
}
