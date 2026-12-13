# TwinQuant: Learnable Subspace Decomposition for 4-Bit LLM Quantization

<p align="center">
  <a href="https://arxiv.org/abs/2606.01556"><img src="https://img.shields.io/badge/arXiv-2606.01556-b31b1b.svg" alt="arXiv:2606.01556"></a>
  <a href="https://modelscope.cn/models/Haodong07/Qwen3-8B-TwinQuant-INT4-GS64"><img src="https://img.shields.io/badge/ModelScope-Qwen3--8B--GS64-624aff" alt="Qwen3-8B-TwinQuant-INT4-GS64"></a>
  <a href="https://modelscope.cn/models/Haodong07/Qwen3-14B-TwinQuant-INT4-GS64"><img src="https://img.shields.io/badge/ModelScope-Qwen3--14B--GS64-624aff" alt="Qwen3-14B-TwinQuant-INT4-GS64"></a>
  <a href="https://modelscope.cn/models/Haodong07/Qwen3-32B-TwinQuant-INT4-GS64"><img src="https://img.shields.io/badge/ModelScope-Qwen3--32B--GS64-624aff" alt="Qwen3-32B-TwinQuant-INT4-GS64"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-CC%20BY--NC%204.0-blue.svg" alt="License"></a>
</p>

<p align="center">
  <b>English</b> | <a href="docs/README_zh.md">简体中文</a>
</p>

Official implementation of **[TwinQuant: Learnable Subspace Decomposition for 4-Bit LLM Quantization](https://arxiv.org/abs/2606.01556)**.

**TwinQuant** is an end-to-end 4-bit weight-and-activation (**W4A4**) quantization and serving framework for large language models (supporting **Qwen3-4B / 8B / 14B / 32B**, **Qwen3-30B-A3B MoE**, and **Llama-3.1-8B**). Unlike fixed SVD decompositions that minimize real-valued residual energy without accounting for post-quantization distortion, TwinQuant **jointly learns quantization-friendly decomposed subspaces** over Stiefel (orthogonal) and general linear (invertible) manifolds, and executes both low-rank and residual integer branches through **hardware-adaptive fused CUDA kernels (`SM80+`)** integrated natively into **SGLang `0.5.23`**.

---

## Overview

<p align="center">
  <img src="docs/assets/overview.svg" width="100%" alt="TwinQuant Overall Framework">
</p>
<p align="center">
  <em><b>Overall Framework of TwinQuant.</b> Each linear projection is decomposed into low-rank and residual branches, reshaped jointly via learnable global orthogonal and layer-specific invertible transforms, and folded offline for zero-overhead 4-bit deployment.</em>
</p>

---

## Released Checkpoints

| Model | Precision (`down_proj` INT8) | Group Size | Rank | Weight Size | ModelScope Checkpoint |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Qwen3-8B** | W4A4 | `GS64` | 64 | **6.77 GiB** | [`Haodong07/Qwen3-8B-TwinQuant-INT4-GS64`](https://modelscope.cn/models/Haodong07/Qwen3-8B-TwinQuant-INT4-GS64) |
| **Qwen3-14B** | W4A4 | `GS64` | 64 | **11.35 GiB** | [`Haodong07/Qwen3-14B-TwinQuant-INT4-GS64`](https://modelscope.cn/models/Haodong07/Qwen3-14B-TwinQuant-INT4-GS64) |
| **Qwen3-32B** | W4A4 | `GS64` | 64 | **22.68 GiB** | [`Haodong07/Qwen3-32B-TwinQuant-INT4-GS64`](https://modelscope.cn/models/Haodong07/Qwen3-32B-TwinQuant-INT4-GS64) |
| **Qwen3-8B** | W4A4 | `GS32` | 64 | **6.98 GiB** | [`Haodong07/Qwen3-8B-TwinQuant-W4A4`](https://modelscope.cn/models/Haodong07/Qwen3-8B-TwinQuant-W4A4) |
| **Qwen3-14B** | W4A4 | `GS32` | 64 | **11.74 GiB** | [`Haodong07/Qwen3-14B-TwinQuant-W4A4`](https://modelscope.cn/models/Haodong07/Qwen3-14B-TwinQuant-W4A4) |
| **Qwen3-32B** | W4A4 | `GS32` | 64 | **23.60 GiB** | [`Haodong07/Qwen3-32B-TwinQuant-W4A4`](https://modelscope.cn/models/Haodong07/Qwen3-32B-TwinQuant-W4A4) |
| **Llama-3.1-8B-Instruct** | W4A4 | `GS32` | 64 | **6.66 GiB** | [`Haodong07/Llama-3.1-8B-Instruct-TwinQuant-W4A4`](https://modelscope.cn/models/Haodong07/Llama-3.1-8B-Instruct-TwinQuant-W4A4) |

---

## Main Results

### 1. Accuracy Across `Qwen3-8B / 14B / 32B` (`lm-eval 0.4.12`, 7 Standard Benchmarks)

| Model | Precision | WikiText-2 Word PPL (↓) | ARC-E (`norm`) | ARC-C (`norm`) | HellaSwag (`norm`) | PIQA (`norm`) | LAMBADA (`acc`) | WinoGrande (`acc`) | 6-Task Avg (↑) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen3-8B** | BF16 | 12.75 | 81.02 | 56.40 | 74.87 | 77.48 | 64.18 | 67.72 | 70.28% |
| **Qwen3-8B** | **TwinQuant INT4-GS64** | **13.09** | **79.42** | **55.03** | **73.64** | **77.26** | **62.74** | **67.09** | **69.20%** (98.5% retained) |
| **Qwen3-14B** | BF16 | 11.13 | 82.96 | 60.24 | 78.77 | 79.71 | 67.90 | 73.17 | 73.79% |
| **Qwen3-14B** | **TwinQuant INT4-GS64** | **11.34** | **82.32** | **61.60** | **77.56** | **80.03** | **68.15** | **71.98** | **73.61%** (99.8% retained) |
| **Qwen3-32B** | BF16 | 9.68 | 83.17 | 61.01 | 82.67 | 82.05 | 67.13 | 73.17 | 74.86% |
| **Qwen3-32B** | **TwinQuant INT4-GS64** | **9.84** | **82.37** | **61.78** | **81.27** | **81.39** | **67.59** | **71.19** | **74.26%** (99.2% retained) |

*(For `GS128, r=128` comparisons across LLaMA3-3B/8B and Qwen3-4B/8B/14B/32B against RTN, GPTQ, AWQ, SmoothQuant, QuaRot, SpinQuant, SVDQuant, and FlatQuant, see Tables 1, 4, and 5 of [arXiv:2606.01556](https://arxiv.org/abs/2606.01556).)*

### 2. SGLang `0.5.23` End-to-End Serving Performance (Single RTX 4090 48 GB)

Measured against unmodified official SGLang `0.5.23` (`I = 128, O = 128`, 10-bucket decode CUDA Graphs enabled):

| Model | Weight VRAM | Single-Stream `TPOT` (`B=1`) | Batched Pure Decode (`B=8`) | Batched Pure Decode (`B=32`) | Online HTTP `launch_server` (`C=1..16`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Qwen3-8B** (Official SGLang BF16) | 15.28 GB | 16.32 ms (`61.3 tok/s`) | 458.3 tok/s | 1,642.1 tok/s | 60.8 – 808.6 out tok/s |
| **Qwen3-8B** (**TwinQuant INT4-GS64**) | **6.89 GB (-54.9%)** | **9.00 ms (`111.1 tok/s`, `1.81x`)** | **779.3 tok/s (`1.70x`)** | **2,593.5 tok/s (`1.58x`)** | **108.9 – 1,267.8 out tok/s (`1.57x–1.79x`)** |
| **Qwen3-32B** (Official BF16 64L GPU Baseline) | 61.04 GB (OOM on 48G) | 66.57 ms (`15.0 tok/s`) | 114.2 tok/s | 412.7 tok/s | 15.0 – 204.7 out tok/s |
| **Qwen3-32B** (**TwinQuant INT4-GS64**) | **22.98 GB (-62.4%)** | **30.03 ms (`33.3 tok/s`, `2.22x`)** | **250.5 tok/s (`2.19x`)** | **823.5 tok/s (`2.00x`)** | **32.8 – 380.5 out tok/s (`1.86x–2.19x`)** |

---

## Installation

### 1. Training, Export & Native Evaluation Environment

Requires Linux `x86_64`, Python `3.11+`, and CUDA `12.4+` / `13.0+` on an `SM80+` NVIDIA GPU (Ampere, Ada, Hopper):

```bash
conda create -n twinquant python=3.11 pip -y
conda activate twinquant

pip install -U pip setuptools wheel
pip install -r requirements.txt
pip install --no-deps -e .
```

CUDA extensions under `twinquant/kernels/csrc/` compile automatically on first use for the detected GPU capability and cache under `.cache/sm<arch>/`.

### 2. SGLang `0.5.23` High-Throughput Serving Environment

Install the locked SGLang `0.5.23` runtime in an isolated virtual environment and register the TwinQuant plugin entry point (zero upstream wheel modifications; see [`environments/sglang/README.md`](environments/sglang/README.md)):

```bash
# For CUDA 13.0+ drivers (creates .cache/sglang-0.5.23-cu130)
PYTHON=$(which python3.11) bash environments/sglang/install_cu130_candidate.sh

# Or default CUDA 13.4 lock (creates .cache/sglang-0.5.23)
PYTHON=$(which python3.11) bash environments/sglang/install.sh
```

---

## Quick Start

### 1. High-Throughput Inference with SGLang (`launch_server` & `Engine`)

Once `environments/sglang` is installed, pointing `--model-path` to any directory containing `twinquant.json` automatically activates TwinQuant's fused `GS32`/`GS64` execution pipeline:

```bash
# Launch an OpenAI / SGLang compatible HTTP server (Qwen3-8B or Qwen3-32B)
.cache/sglang-0.5.23-cu130/bin/python -m sglang.launch_server \
  --model-path /path/to/Qwen3-8B-TwinQuant-INT4-GS64 \
  --host 0.0.0.0 --port 30000

# Run standard offline Engine or online HTTP throughput/latency benchmarks
.cache/sglang-0.5.23-cu130/bin/python scripts/sglang_benchmark.py \
  --model-path /path/to/Qwen3-8B-TwinQuant-INT4-GS64 --mode engine
```

Offline Python API:

```python
import sglang

if __name__ == "__main__":
    engine = sglang.Engine(model_path="/path/to/Qwen3-8B-TwinQuant-INT4-GS64")
    try:
        out = engine.generate(
            "Explain why learnable subspace decomposition improves 4-bit LLM quantization.",
            sampling_params={"temperature": 0.0, "max_new_tokens": 128},
        )
        print(out["text"])
    finally:
        engine.shutdown()
```

### 2. Training (`train.py`)

Training, export, and evaluation are decoupled into three independent entry points (`train.py`, `export.py`, `evaluate.py`). `--gpus` for training and export specifies physical GPU IDs:

```bash
# Dense Qwen3 models (supports --group-size 32 [default] or --group-size 64 / GROUP_SIZE=64)
bash scripts/train_qwen.sh 4B --group-size 64 --gpus 0 --output-root runs/qwen3-4b-gs64
bash scripts/train_qwen.sh 8B --group-size 64 --gpus 0 --output-root runs/qwen3-8b-gs64
bash scripts/train_qwen.sh 14B --group-size 64 --gpus 0,1 --output-root runs/qwen3-14b-gs64
bash scripts/train_qwen.sh 32B --group-size 64 --gpus 0,1 --output-root runs/qwen3-32b-gs64

# MoE Qwen3-30B-A3B (supports MOE_BACKEND=reference or MOE_BACKEND=optimized)
MOE_BACKEND=optimized bash scripts/train_qwen.sh 30B-A3B --gpus 0,1 --output-root runs/qwen3-30b-a3b

# Llama-3.1-8B
bash scripts/train_llama.sh --group-size 64 --gpus 0 --output-root runs/llama3.1-8b-gs64
```

- Pipeline stages execute sequentially: `data -> svd -> rotate -> gptq -> train`, producing `RUN/qat/training.pt` and `RUN/training_result.json`.
- Use `--phase smoke` for fast end-to-end verification, `--print-config` to preview resolved hyperparameters without touching GPUs, and `--resume-run --output-root RUN` for single-GPU checkpoint resumption.

### 3. Standalone Integer Deployment Export (`export.py`)

Fold learned rotations/smoothing, verify live-vs-reloaded integer operator parity, and materialize a self-contained `twinquant_inference_v1` deployment under `RUN/final/`:

```bash
RUN_ROOT=runs/qwen3-8b-gs64 GPUS=0 bash scripts/export.sh
# Equivalent direct CLI:
python export.py --run-root runs/qwen3-8b-gs64 --gpus 0
```

### 4. Dataset Accuracy Evaluation (`evaluate.py`)

Evaluate `WikiText-2` perplexity and 6 zero-shot tasks (`arc_easy,arc_challenge,hellaswag,piqa,lambada_openai,winogrande`) under either the native integer runtime or the SGLang full-vocabulary scoring worker (`--gpus` is relative to `CUDA_VISIBLE_DEVICES`; pass `ONLINE=true` on first run to cache datasets into `datasets/`):

```bash
# 1. Native integer runtime evaluation
MODEL_PATH=/path/to/Qwen3-8B-TwinQuant-INT4-GS64 \
  GPUS=0 OUTPUT_PATH=results/qwen8b_native.json \
  bash scripts/evaluate.sh

# 2. SGLang fused runtime full-vocabulary evaluation
MODEL_PATH=/path/to/Qwen3-8B-TwinQuant-INT4-GS64 \
  EVALUATION_RUNTIME=sglang SGLANG_EXECUTION_PROFILE=adaptive \
  OUTPUT_PATH=results/qwen8b_sglang.json \
  bash scripts/evaluate.sh

# 3. Original HuggingFace BF16 baseline evaluation
MODEL_PATH=/path/to/Qwen3-8B MODEL_TYPE=hf DTYPE=bfloat16 \
  GPUS=0 OUTPUT_PATH=results/qwen8b_bf16.json \
  bash scripts/evaluate.sh
```

---

## Repository Structure

```text
TwinQuant/
├── train.py                        # Standalone 5-stage quantization training entry point
├── export.py                       # Standalone integer deployment export & parity verifier
├── evaluate.py                     # Official lm-eval PPL & 6-task zero-shot evaluation entry
├── scripts/                        # Reproducible shell wrappers & unified SGLang benchmark CLI
│   ├── train_qwen.sh
│   ├── train_llama.sh
│   ├── export.sh
│   ├── evaluate.sh
│   └── sglang_benchmark.py
├── twinquant/
│   ├── adapters/                   # Model family specs (Qwen3 dense, Qwen3 MoE, Llama)
│   ├── training/                   # SVD, Stiefel/GL rotation, spread GPTQ, windowed CE/KD QAT
│   ├── exporting/                  # Transform folding & twinquant_inference_v1 shard export
│   ├── inference/                  # Frozen NativeInt4Linear, grouped MoE experts & loader
│   ├── evaluation/                 # Batched lm-eval harness, ExactGraph & SGLang IPC client
│   ├── integrations/sglang/        # SGLang 0.5.23 plugin, R1 folding, fused decoder & worker
│   ├── kernels/                    # Unified GS32/GS64 INT4/INT8 CUDA kernels (csrc/)
│   ├── data/ & artifacts/          # Offline dataset block caching & atomic serialization
├── environments/sglang/            # Hashed SGLang 0.5.23 lockfiles, installers & wheel auditors
├── docs/                           # Architecture boundaries, SGLang guide & Chinese README
└── tests/                          # CPU & GPU unit/integration test suite
```

Further technical documentation:
- [Package Architecture & Deployment Format (`docs/architecture.md`)](docs/architecture.md)
- [SGLang 0.5.23 Fused Execution Guide (`docs/sglang_integration.md`)](docs/sglang_integration.md)

## Running Tests

```bash
python -m pytest -q
python -m pytest -q -m gpu
```

---

## Citation

If you find TwinQuant useful in your research or deployment, please cite our paper:

```bibtex
@article{wang2026twinquant,
  title={TwinQuant: Learnable Subspace Decomposition for 4-Bit LLM Quantization},
  author={Wang, Haodong and Liu, Junjie and Hong, Zicong and Liu, Qianli and Lin, Jian and Guo, Song and Chen, Xu},
  journal={arXiv preprint arXiv:2606.01556},
  year={2026}
}
```
