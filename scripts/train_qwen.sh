#!/usr/bin/env bash
# Compact training configuration: CLI arguments > environment variables > defaults below.
# auto selects phase defaults; explicit numbers override them. See docs/qwen_fresh_training.md.
set -euo pipefail
MODEL_SIZE="${MODEL_SIZE:-8B}" # Qwen size: 4B / 8B / 14B / 32B / 30B-A3B; also accepted as the first positional argument
if [[ $# -gt 0 && "$1" != --* && "$1" != -h ]]; then MODEL_SIZE="$1"; shift; fi
case "$MODEL_SIZE" in 4B|8B|14B|32B|30B-A3B) ;; *) echo "MODEL_SIZE must be 4B, 8B, 14B, 32B, or 30B-A3B" >&2; exit 2;; esac

# Run options
MODEL_PATH="${MODEL_PATH:-/public/models/Qwen3-${MODEL_SIZE}}" # Original model directory
OUTPUT_ROOT="${OUTPUT_ROOT:-}" # Empty: create a timestamped directory under runs/
GPUS="${GPUS:-auto}" # Physical GPU IDs, e.g. 0 or 0,1; 32B/full MoE use two; MoE phase=qat also supports 0,1,2,3
SMOOTH_DATASET="${SMOOTH_DATASET:-/public/datasets/WikiText2}" # WikiText dataset directory
LONGALIGN_PATH="${LONGALIGN_PATH:-/public/datasets/LongAlign-10k/long.jsonl}" # LongAlign data file
GROUP_SIZE="${GROUP_SIZE:-32}" # Shared quantization group size: 32 or 64 (dense only)
PHASE="${PHASE:-all}" # all: full training; smoke: pipeline check; qat: fresh optimizer from GPTQ_SOURCE_RUN
MOE_BACKEND="${MOE_BACKEND:-reference}" # reference or optimized; identical training budget and objectives
GPTQ_SOURCE_RUN="${GPTQ_SOURCE_RUN:-}" # Read-only completed GPTQ source for phase=qat (MoE only)
MOE_QUALITY="${MOE_QUALITY:-baseline}" # Quality presets are documented in docs/moe_quality.md
DENSE_QUALITY="${DENSE_QUALITY:-auto}" # Dense quality presets: auto (gs64_full for GS64, baseline for GS32) / baseline / fidelity / gs64_scales / gs64_full
RESUME_RUN="${RESUME_RUN:-false}" # true: resume a single-GPU run from explicit OUTPUT_ROOT with the same configuration
PRINT_CONFIG="${PRINT_CONFIG:-false}" # true: print the compact configuration without loading the model
QAT_FROZEN_GEMM="${QAT_FROZEN_GEMM:-chunked}" # chunked: reference; full: experimental frozen-suffix GEMM
QAT_ARITHMETIC="${QAT_ARITHMETIC:-qdq}" # qdq: reference training; integer: SM90 deployment forward during final QAT

# Training controls explored in previous experiments
QAT_STEPS="${QAT_STEPS:-auto}" # Correction steps per window: full=64, smoke=1
QAT_KD_WEIGHT="${QAT_KD_WEIGHT:-auto}" # Final KD weight: default=0.1; 0 disables it
QAT_TEMPERATURE="${QAT_TEMPERATURE:-auto}" # Final KD temperature: default=1.0
RANK_SPREAD_WEIGHT="${RANK_SPREAD_WEIGHT:-auto}" # Activation concentration penalty during local Q/S learning; default 0.01, 0 disables it

# Other settings are fixed in twinquant/training/pipeline/options.py; resolved_config.json records all values.
source "$(dirname -- "${BASH_SOURCE[0]}")/_common.sh"
value_arg model-path "$MODEL_PATH"
value_arg output-root "$OUTPUT_ROOT"
value_arg gpus "$GPUS"
value_arg smooth-dataset "$SMOOTH_DATASET"
value_arg longalign-path "$LONGALIGN_PATH"
value_arg phase "$PHASE"
value_arg group-size "$GROUP_SIZE"
value_arg moe-backend "$MOE_BACKEND"
value_arg gptq-source-run "$GPTQ_SOURCE_RUN"
value_arg moe-quality "$MOE_QUALITY"
value_arg dense-quality "$DENSE_QUALITY"
bool_arg resume-run "$RESUME_RUN"
bool_arg print-config "$PRINT_CONFIG"
value_arg qat-frozen-gemm "$QAT_FROZEN_GEMM"
value_arg qat-arithmetic "$QAT_ARITHMETIC"
value_arg qat-steps "$QAT_STEPS"
value_arg qat-kd-weight "$QAT_KD_WEIGHT"
value_arg qat-temperature "$QAT_TEMPERATURE"
value_arg rank-spread-weight "$RANK_SPREAD_WEIGHT"
exec "$run_python" train.py "${args[@]}" "$@"
