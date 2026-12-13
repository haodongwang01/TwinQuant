# TwinQuant：面向 4-Bit 大模型量化的可学习子空间分解框架

<p align="center">
  <a href="https://arxiv.org/abs/2606.01556"><img src="https://img.shields.io/badge/arXiv-2606.01556-b31b1b.svg" alt="arXiv:2606.01556"></a>
  <a href="https://modelscope.cn/models/Haodong07/Qwen3-8B-TwinQuant-INT4-GS64"><img src="https://img.shields.io/badge/ModelScope-Qwen3--8B--GS64-624aff" alt="Qwen3-8B-TwinQuant-INT4-GS64"></a>
  <a href="https://modelscope.cn/models/Haodong07/Qwen3-14B-TwinQuant-INT4-GS64"><img src="https://img.shields.io/badge/ModelScope-Qwen3--14B--GS64-624aff" alt="Qwen3-14B-TwinQuant-INT4-GS64"></a>
  <a href="https://modelscope.cn/models/Haodong07/Qwen3-32B-TwinQuant-INT4-GS64"><img src="https://img.shields.io/badge/ModelScope-Qwen3--32B--GS64-624aff" alt="Qwen3-32B-TwinQuant-INT4-GS64"></a>
  <a href="../LICENSE"><img src="https://img.shields.io/badge/License-CC%20BY--NC%204.0-blue.svg" alt="License"></a>
</p>

<p align="center">
  <a href="../README.md">English</a> | <b>简体中文</b>
</p>

论文 **[TwinQuant: Learnable Subspace Decomposition for 4-Bit LLM Quantization](https://arxiv.org/abs/2606.01556)** 的官方代码实现。

**TwinQuant** 是一套端到端的大语言模型 4-bit 权重-激活全量化（**W4A4**）训练与高吞吐推理框架，完整支持 **Qwen3-4B / 8B / 14B / 32B**、**Qwen3-30B-A3B MoE** 与 **Llama-3.1-8B**。不同于传统固定 SVD 仅最小化实值残差能量而忽略量化后失真的做法，TwinQuant 在 Stiefel 正交流形与一般线性可逆流形上**联合学习量化友好的低秩与残差分解子空间**，并通过**硬件自适应融合整数 CUDA 内核（`SM80+`）**无缝接入官方 **SGLang `0.5.23`** 生产级推理引擎。

---

## 框架概览

<p align="center">
  <img src="assets/overview.svg" width="100%" alt="TwinQuant 整体框架设计">
</p>
<p align="center">
  <em><b>TwinQuant 整体框架。</b> 将每个线性层分解为低秩与残差双分支，联合学习全局正交旋转与逐层可逆变换使双分支均易于量化，并在离线导出时折叠全部变换，实现零额外变换开销的 4-bit 推理部署。</em>
</p>

---

## 开源量化权重

| 模型 | 位宽（`down_proj` INT8） | 分组大小 | 低秩秩数 | 权重体积 | ModelScope 下载地址 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Qwen3-8B** | W4A4 | `GS64` | 64 | **6.77 GiB** | [`Haodong07/Qwen3-8B-TwinQuant-INT4-GS64`](https://modelscope.cn/models/Haodong07/Qwen3-8B-TwinQuant-INT4-GS64) |
| **Qwen3-14B** | W4A4 | `GS64` | 64 | **11.35 GiB** | [`Haodong07/Qwen3-14B-TwinQuant-INT4-GS64`](https://modelscope.cn/models/Haodong07/Qwen3-14B-TwinQuant-INT4-GS64) |
| **Qwen3-32B** | W4A4 | `GS64` | 64 | **22.68 GiB** | [`Haodong07/Qwen3-32B-TwinQuant-INT4-GS64`](https://modelscope.cn/models/Haodong07/Qwen3-32B-TwinQuant-INT4-GS64) |
| **Qwen3-8B** | W4A4 | `GS32` | 64 | **6.98 GiB** | [`Haodong07/Qwen3-8B-TwinQuant-W4A4`](https://modelscope.cn/models/Haodong07/Qwen3-8B-TwinQuant-W4A4) |
| **Qwen3-14B** | W4A4 | `GS32` | 64 | **11.74 GiB** | [`Haodong07/Qwen3-14B-TwinQuant-W4A4`](https://modelscope.cn/models/Haodong07/Qwen3-14B-TwinQuant-W4A4) |
| **Qwen3-32B** | W4A4 | `GS32` | 64 | **23.60 GiB** | [`Haodong07/Qwen3-32B-TwinQuant-W4A4`](https://modelscope.cn/models/Haodong07/Qwen3-32B-TwinQuant-W4A4) |
| **Llama-3.1-8B-Instruct** | W4A4 | `GS32` | 64 | **6.66 GiB** | [`Haodong07/Llama-3.1-8B-Instruct-TwinQuant-W4A4`](https://modelscope.cn/models/Haodong07/Llama-3.1-8B-Instruct-TwinQuant-W4A4) |

---

## 实验结果摘要

### 1. `Qwen3-8B / 14B / 32B` 七任务数据集精度对比（`lm-eval 0.4.12`）

| 模型 | 精度 | WikiText-2 Word PPL (↓) | ARC-E (`norm`) | ARC-C (`norm`) | HellaSwag (`norm`) | PIQA (`norm`) | LAMBADA (`acc`) | WinoGrande (`acc`) | 6 项平均 (↑) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen3-8B** | BF16 | 12.75 | 81.02 | 56.40 | 74.87 | 77.48 | 64.18 | 67.72 | 70.28% |
| **Qwen3-8B** | **TwinQuant INT4-GS64** | **13.09** | **79.42** | **55.03** | **73.64** | **77.26** | **62.74** | **67.09** | **69.20%**（保持率 98.5%） |
| **Qwen3-14B** | BF16 | 11.13 | 82.96 | 60.24 | 78.77 | 79.71 | 67.90 | 73.17 | 73.79% |
| **Qwen3-14B** | **TwinQuant INT4-GS64** | **11.34** | **82.32** | **61.60** | **77.56** | **80.03** | **68.15** | **71.98** | **73.61%**（保持率 99.8%） |
| **Qwen3-32B** | BF16 | 9.68 | 83.17 | 61.01 | 82.67 | 82.05 | 67.13 | 73.17 | 74.86% |
| **Qwen3-32B** | **TwinQuant INT4-GS64** | **9.84** | **82.37** | **61.78** | **81.27** | **81.39** | **67.59** | **71.19** | **74.26%**（保持率 99.2%） |

### 2. SGLang `0.5.23` 端到端推理与并发服务性能（单卡 RTX 4090 48 GB，`I=128, O=128`）

| 模型 | 权重显存 | 单流解码 `TPOT` (`B=1`) | 批量纯解码 (`B=8`) | 批量纯解码 (`B=32`) | 原生 HTTP `launch_server` (`C=1..16`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Qwen3-8B**（官方 SGLang BF16） | 15.28 GB | 16.32 ms (`61.3 tok/s`) | 458.3 tok/s | 1,642.1 tok/s | 60.8 – 808.6 out tok/s |
| **Qwen3-8B**（**TwinQuant INT4-GS64**） | **6.89 GB (-54.9%)** | **9.00 ms (`111.1 tok/s`, `1.81x`)** | **779.3 tok/s (`1.70x`)** | **2,593.5 tok/s (`1.58x`)** | **108.9 – 1,267.8 out tok/s (`1.57x–1.79x`)** |
| **Qwen3-32B**（官方 BF16 64 层纯 GPU 基线） | 61.04 GB (48G OOM) | 66.57 ms (`15.0 tok/s`) | 114.2 tok/s | 412.7 tok/s | 15.0 – 204.7 out tok/s |
| **Qwen3-32B**（**TwinQuant INT4-GS64**） | **22.98 GB (-62.4%)** | **30.03 ms (`33.3 tok/s`, `2.22x`)** | **250.5 tok/s (`2.19x`)** | **823.5 tok/s (`2.00x`)** | **32.8 – 380.5 out tok/s (`1.86x–2.19x`)** |

---

## 环境安装与快速上手

### 1. 环境准备

```bash
# (1) 训练、导出与原生评测环境
conda create -n twinquant python=3.11 pip -y
conda activate twinquant
pip install -U pip setuptools wheel
pip install -r requirements.txt
pip install --no-deps -e .

# (2) 独立锁定的 SGLang 0.5.23 高性能推理环境（详见 environments/sglang/README.md）
PYTHON=$(which python3.11) bash environments/sglang/install_cu130_candidate.sh
```

### 2. SGLang 在线服务与性能基准测试

```bash
# 启动原生 SGLang HTTP 服务（支持 8B / 14B / 32B TwinQuant 权重目录）
.cache/sglang-0.5.23-cu130/bin/python -m sglang.launch_server \
  --model-path /path/to/Qwen3-8B-TwinQuant-INT4-GS64 \
  --host 0.0.0.0 --port 30000

# 离线 Engine 或在线 HTTP 延迟/吞吐基准测试
.cache/sglang-0.5.23-cu130/bin/python scripts/sglang_benchmark.py \
  --model-path /path/to/Qwen3-8B-TwinQuant-INT4-GS64 --mode engine
```

### 3. 训练、独立导出与数据集评测

训练、导出与评测分别由 `train.py`、`export.py`、`evaluate.py` 独立启动：

```bash
# 1. 训练（--group-size 支持 32 或 64；单卡支持 --resume-run，--phase smoke 用于快速验证）
bash scripts/train_qwen.sh 8B --group-size 64 --gpus 0,1 --output-root runs/qwen3-8b-gs64
bash scripts/train_llama.sh --group-size 64 --gpus 0 --output-root runs/llama3.1-8b-gs64

# 2. 独立导出至 runs/qwen3-8b-gs64/final
RUN_ROOT=runs/qwen3-8b-gs64 GPUS=0 bash scripts/export.sh

# 3. 数据集精度评测（首次拉取评测集可加 ONLINE=true，落盘后默认纯离线复现）
MODEL_PATH=/path/to/Qwen3-8B-TwinQuant-INT4-GS64 \
  EVALUATION_RUNTIME=sglang SGLANG_EXECUTION_PROFILE=adaptive \
  OUTPUT_PATH=results/qwen8b_sglang.json \
  bash scripts/evaluate.sh
```

更多细节请参阅 [架构与部署格式说明 (`docs/architecture.md`)](architecture.md) 与 [SGLang 集成说明 (`docs/sglang_integration.md`)](sglang_integration.md)。

---

## 引用

```bibtex
@article{wang2026twinquant,
  title={TwinQuant: Learnable Subspace Decomposition for 4-Bit LLM Quantization},
  author={Wang, Haodong and Liu, Junjie and Hong, Zicong and Liu, Qianli and Lin, Jian and Guo, Song and Chen, Xu},
  journal={arXiv preprint arXiv:2606.01556},
  year={2026}
}
```
