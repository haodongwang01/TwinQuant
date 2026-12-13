# TwinQuant Architecture

Training, deployment export, evaluation, and SGLang serving have strict one-way package boundaries. The public Python API (`twinquant/__init__.py`) lazily exposes `TrainConfig`, `PipelineOptions`, `ExportConfig`, `EvalConfig`, `train()`, `export_model()`, and `evaluate()`.

## 1. Package Boundaries

- `adapters/`: Model family specifications (Qwen3 dense, Qwen3 MoE, Llama), projection metadata, and RoPE helpers. Does not import training, inference, evaluation, or integrations.
- `data/` & `artifacts/`: Tokenization/dataset block preparation and atomic file serialization.
- `kernels/`: Hardware-adaptive SM80+ CUDA extensions (`build_cache.py`) and unified `template<int GroupSize>` (`GroupSize in {32, 64}`) signed INT4/INT8 kernels (`integer_common.cuh`, `integer_m8_stage.cuh`, `integer_core.cuh`, `adaptive_prefill.cuh`, `cooperative_direct.cuh`, `row_norm.cu`, `qkv.cu`, `activation.cu`, `normalization.cu`, `moe.cu`, `gptq.cu`).
- `training/`: Five-stage quantization pipeline (`data -> svd -> rotate -> gptq -> train`). Imports `adapters`, `data`, `artifacts`, and `kernels` only.
- `inference/`: Frozen integer modules (`NativeInt4Linear`, grouped MoE experts, `FrozenRotation`) and `twinquant_inference_v1` shard validation/loading.
- `exporting/`: Isolated export bridge converting completed QAT checkpoints into self-contained `RUN/final/` integer deployments and verifying live vs. reloaded logits parity.
- `evaluation/`: Official `lm-eval` WikiText-2 PPL and 6-task zero-shot evaluation supporting both `--runtime native` (via `inference/` and `ExactGraph`) and `--runtime sglang` (via isolated IPC to `integrations/sglang/scoring_worker.py`).
- `integrations/sglang/`: Pinned SGLang `0.5.23` plugin, manifest-verified model loader, load-time FP32 `R1` boundary rotation folding, fused norm/projection/activation execution, preallocated `IntegerWorkspace` decode CUDA Graph hooks, and full-vocabulary evaluation scoring worker.

## 2. Deployment Format (`twinquant_inference_v1`)

```text
RUN/final/
  twinquant.json
  config.json
  tokenizer.json, tokenizer_config.json, ...
  root.safetensors
  layer_000.safetensors, layer_001.safetensors, ...
```

Each quantized linear projection stores signed packed INT4 (`uint8`, two 4-bit two's-complement nibbles per byte) or INT8 (`int8`) codes with FP16 per-group scales (`group_size` 32 or 64) for `e` (residual), `rtl2` (rank-64 input factor), and `l1r` (rank-64 output factor), plus optional FP32 `smoothing` and `bias`. Shard sizes and SHA-256 digests are verified before tensor loading.
