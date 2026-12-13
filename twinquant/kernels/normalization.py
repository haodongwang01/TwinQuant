"""Frozen RMSNorm pointwise fusion with the installed FP32 mean reduction."""

from functools import lru_cache
from pathlib import Path

import torch


def reference_rms_norm(inputs, weight, epsilon):
    value = inputs.float()
    variance = value.pow(2).mean(-1, keepdim=True)
    normalized = value * torch.rsqrt(variance + epsilon)
    return weight * normalized.to(inputs.dtype)


@lru_cache(maxsize=1)
def _extension():
    from .build_cache import load_cuda_extension, require_cuda_capability
    require_cuda_capability()
    load_cuda_extension("twinquant_norm_v1", [Path(__file__).resolve().parent / "csrc/normalization.cu"], "h200_norm")
    return torch.ops.twinquant_norm


@lru_cache(maxsize=None)
def _supported_device(index):
    return torch.cuda.get_device_capability(index) >= (8, 0)


def exact_rms_norm(inputs, weight, epsilon):
    if (torch.is_grad_enabled() or not inputs.is_cuda
            or torch.is_autocast_enabled("cuda")
            or inputs.dtype not in (torch.float16, torch.bfloat16)
            or weight.dtype != inputs.dtype or weight.device != inputs.device
            or inputs.requires_grad or weight.requires_grad
            or inputs.ndim < 1 or weight.ndim != 1
            or inputs.shape[-1] != weight.numel()
            or not 0 < inputs.numel() <= 2**31 - 1
            or not inputs.is_contiguous() or not weight.is_contiguous()
            or inputs.is_neg() or weight.is_neg()
            or not _supported_device(inputs.device.index)):
        return reference_rms_norm(inputs, weight, epsilon)
    operators=_extension()
    if torch.__version__ != '2.10.0+cu130':
        return operators.exact_rms_norm_original(inputs,weight,epsilon)
    return operators.exact_rms_norm(inputs, weight, epsilon)
