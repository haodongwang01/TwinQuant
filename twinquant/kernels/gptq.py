"""Ordered column feedback for expert-local GPTQ; no change to weight codes."""

from functools import lru_cache
from pathlib import Path

import torch


@lru_cache(maxsize=1)
def extension():
    from .build_cache import load_cuda_extension

    root = Path(__file__).resolve().parent
    load_cuda_extension(
        "twinquant_gptq_v1", [root / "csrc" / "gptq.cu"], "gptq_columns",
    )
    return torch.ops.twinquant_gptq


def quantize_columns(block, inverse, scales, start, group, bits):
    return extension().columns(block.contiguous(), inverse.contiguous(), scales, start, group, bits)
