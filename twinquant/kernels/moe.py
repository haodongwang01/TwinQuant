"""Shared grouped integer CUDA operators; no model or autograd imports."""
from functools import lru_cache
from pathlib import Path
import torch

@lru_cache(maxsize=1)
def extension():
    from .build_cache import load_cuda_extension

    root = Path(__file__).resolve().parent
    load_cuda_extension("twinquant_moe_v1", [root / "csrc" / "moe.cu"], "moe_int4")
    return torch.ops.twinquant_moe
