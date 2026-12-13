# TwinQuant SGLang 0.5.23 Runtime Environment

This directory defines the pinned, verifiable **SGLang `0.5.23`** runtime environment and lightweight plugin distribution (`twinquant-sglang-runtime`) used to serve TwinQuant `GS32` and `GS64` integer deployments without modifying any upstream `sglang`, `sglang-kernel`, or `flashinfer-python` wheel files.

## 1. Install the TwinQuant SGLang Environment

Use Python `3.11` on Linux `x86_64`:

```bash
# Default CUDA 13.4 lock (requirements.lock)
PYTHON=/path/to/python3.11 bash environments/sglang/install.sh

# CUDA 13.0 driver lock (requirements-cu130.lock -> .cache/sglang-0.5.23-cu130)
PYTHON=/path/to/python3.11 bash environments/sglang/install_cu130_candidate.sh
```

The installer creates an isolated virtual environment, verifies all hashed release dependencies (`torch==2.14.1`, `transformers==5.19.0`, `sglang==0.5.23`, `sglang-kernel==0.4.10`, `flashinfer-python==0.7.2`), and registers the plugin entry point (`pip install --no-deps -e environments/sglang`).

Do **not** install `lm-eval` directly into this virtual environment so its locked package versions remain unchanged. For dataset likelihood evaluation (`evaluate.py --runtime sglang`), invoke `evaluate.py` from the evaluation Python environment and pass `--sglang-python .cache/sglang-0.5.23-cu130/bin/python`.

## 2. Verify Wheel & Lock Integrity

```bash
.cache/sglang-0.5.23-cu130/bin/python environments/sglang/verify_candidate.py \
  --requirements environments/sglang/requirements-cu130.lock \
  --output /tmp/sglang_env_audit.json
```

`verify_candidate.py` checks every locked dependency version and verifies the SHA-256 `RECORD` digests of all installed files in `sglang`, `sglang-kernel`, and `flashinfer-python`.

## 3. Clean Official BF16 Control Environment (Optional)

To build an untouched official SGLang `0.5.23` control environment (without TwinQuant or its plugin) for apples-to-apples BF16 benchmarking:

```bash
TWINQUANT_SGLANG_LOCK="$PWD/environments/sglang/requirements-cu130.lock" \
  PYTHON=/path/to/python3.11 bash environments/sglang/install_official.sh \
  "$PWD/.cache/sglang-0.5.23-cu130-official"
```

## 4. JIT Cache Isolation

TwinQuant automatically scopes `SGLANG_CACHE_DIR` and `FLASHINFER_WORKSPACE_BASE` to `sys.prefix/.cache/sglang` before importing SGLang so independent virtual environments never overwrite each other's compiled FlashInfer JIT binaries. Native TwinQuant CUDA kernels compile on demand for the detected GPU architecture (`SM80+`, e.g., `.cache/sm89/` on Ada RTX 4090 or `.cache/sm90/` on Hopper H100/H200).
