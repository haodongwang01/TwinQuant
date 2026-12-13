# TwinQuant SGLang Integration

`twinquant.integrations.sglang` integrates TwinQuant GS32 and GS64 integer checkpoints directly into an unmodified official SGLang `0.5.23` installation via the `sglang.srt.plugins` entry point (`twinquant = "twinquant.integrations.sglang.plugin:register"`).

## 1. Environment Setup

Install the locked SGLang `0.5.23` runtime in an isolated virtual environment (see `environments/sglang/README.md`) and register the lightweight plugin metadata:

```bash
pip install --no-deps -e environments/sglang
```

## 2. Native SGLang Serving & Offline Engine

When `--model-path` points to a directory containing `twinquant.json`, the plugin automatically activates TwinQuant's manifest loader, hardware-adaptive SM80+ CUDA kernels, load-time FP32 `R1` embedding/LM-head rotation folding (`embedding_head` for untied Qwen3 models), and 10-bucket (`[1, 2, 3, 4, 6, 8, 12, 16, 24, 32]`) decode CUDA Graphs within the 512 MiB integer scratch bound. Ordinary HuggingFace BF16/FP16 directories pass through untouched.

### Online HTTP Server (Official SGLang CLI)

```bash
.cache/sglang-0.5.23-cu130/bin/python -m sglang.launch_server \
  --model-path /path/to/Qwen3-8B-TwinQuant-INT4-GS64 \
  --host 127.0.0.1 --port 30000
```

Or via TwinQuant's explicit module CLI (`--audit`, `--dry-run`, `--execution-profile`, `--r1-fusion`):

```bash
.cache/sglang-0.5.23-cu130/bin/python -m twinquant.integrations.sglang \
  --model-path /path/to/Qwen3-8B-TwinQuant-INT4-GS64 \
  --execution-profile adaptive --host 127.0.0.1 --port 30000
```

### Offline Python Engine

```python
import sglang

if __name__ == "__main__":
    engine = sglang.Engine(model_path="/path/to/Qwen3-8B-TwinQuant-INT4-GS64")
    try:
        out = engine.generate(
            "Explain low-rank residual integer quantization.",
            sampling_params={"temperature": 0.0, "max_new_tokens": 128},
        )
        print(out["text"])
    finally:
        engine.shutdown()
```

## 3. Fused Execution Pipeline (`adaptive` Profile)

- **Boundary Rotation Folding (`r1_fusion.py`)**: Folds `E @ R1` and `W_head @ R1` in-place in 1024-row FP32 chunks at load time, eliminating runtime `[M, H] @ [H, H]` dense rotations on token IDs and logits.
- **Fused Norm + Quantize (`row_norm.cu`)**: 16-warp single-pass `rms_norm_quantize` (GS32 & GS64, INT4 & INT8) fuses `input_layernorm` / `post_attention_layernorm` with optional FP32 smoothing and group quantization.
- **Attention QKV & QK-Norm-RoPE (`qkv.cu`, `row_norm.cu`)**: `JointQKV` (`M <= 4` cooperative L2-aware row co-scheduled decode) / `SharedProjection` (`M > 4`), followed by single-kernel `qk_norm_rope` with precomputed static `SavedRoPE` `cos/sin` tables.
- **MLP Fused Gate/Up + SwiGLU Quantize (`activation.cu`, `model.py`)**: Shared-input `gate_proj`/`up_proj`, 128-row-aligned transient BF16 scratch slicing within the 512 MiB budget, and single-pass `silu_multiply_quantize` feeding INT8 `down_proj`.
- **Adaptive Tensor Core GEMM & Decode Dispatch (`adaptive_prefill.cuh`, `integer_m8_stage.cuh`, `cooperative_direct.cuh`)**: `ldmatrix.x4` + `cp.async` double-buffered `m16n8k32` MMA (`64x128` / `128x128` tiles) for prefill/large batches, `stage256_int4` / `compact_stage512` for `M=8`, and L2-aware `cooperative_direct` DP4A for `M=1..6` decode.

## 4. Full-Vocabulary Likelihood Evaluation & Benchmarking

```bash
# Full-vocabulary lm-eval scoring through the real SGLang worker
python evaluate.py --runtime sglang \
  --sglang-python .cache/sglang-0.5.23-cu130/bin/python \
  --model-path /path/to/Qwen3-8B-TwinQuant-INT4-GS64 \
  --tasks wikitext --output-path results/qwen8b_sglang_ppl.json

# Standard offline Engine or online HTTP throughput/latency benchmark
.cache/sglang-0.5.23-cu130/bin/python scripts/sglang_benchmark.py \
  --model-path /path/to/Qwen3-8B-TwinQuant-INT4-GS64 --mode engine
```
