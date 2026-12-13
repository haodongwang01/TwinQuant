"""Packed operands and the common gradient-free integer projection forward."""

from dataclasses import dataclass
from collections.abc import Mapping

import torch


@dataclass(frozen=True)
class PackedProjection:
    """Tensor storage only: no model, optimizer or deployment dependencies."""

    in_features: int
    out_features: int
    rank: int
    bits: int
    numerical_mode: str
    parts: Mapping[str, tuple[torch.Tensor, torch.Tensor]]
    smoothing: torch.Tensor | None = None
    bias: torch.Tensor | None = None
    group_size: int = 32

    def __post_init__(self):
        from twinquant.kernels.layout import validate_group_size
        validate_group_size(self.group_size)
        if self.bits not in (4, 8):
            raise ValueError("Native integer projections require 4 or 8 bits")
        if self.numerical_mode not in ("qwen", "packed"):
            raise ValueError("Unknown native integer numerical mode")
        if min(self.in_features, self.out_features, self.rank) < 1:
            raise ValueError("Projection dimensions must be positive")
        parts = {}
        for part, (rows, columns) in {
            "l1r": (self.out_features, self.rank),
            "rtl2": (self.rank, self.in_features),
            "e": (self.out_features, self.in_features),
        }.items():
            packed, scales = self.parts[part]
            groups = (columns + self.group_size - 1) // self.group_size
            width = groups * self.group_size * self.bits // 8
            dtype = torch.uint8 if self.bits == 4 else torch.int8
            if packed.dtype != dtype or tuple(packed.shape) != (rows, width):
                raise ValueError(f"Invalid signed integer weight layout for {part}")
            if scales.dtype != torch.float16 or tuple(scales.shape) != (rows, groups):
                raise ValueError(f"Invalid FP16 group scale layout for {part}")
            if packed.device != scales.device:
                raise ValueError(f"Weight and scale devices disagree for {part}")
            parts[part] = packed.detach().contiguous(), scales.detach().contiguous()
        object.__setattr__(self, "parts", parts)
        for name, width, message in (
            ("smoothing", self.in_features, "Input smoothing shape does not match projection width"),
            ("bias", self.out_features, "Bias shape does not match projection height"),
        ):
            value = getattr(self, name)
            if value is not None:
                if tuple(value.shape) != (width,):
                    raise ValueError(message)
                object.__setattr__(self, name, value.detach().float().contiguous())

    @property
    def weight_bits(self):
        return self.bits

    def storage_nbytes(self):
        tensors = [value for pair in self.parts.values() for value in pair]
        return sum(value.numel() * value.element_size()
                   for value in (*tensors, self.smoothing, self.bias) if value is not None)


def integer_forward(x, *, in_features, out_features, rank, bits, numerical_mode,
                    parts, smoothing=None, bias=None, group_size=32, output_tile_m=None):
    """Keep fused kernels and every activation cast identical for both callers."""
    from twinquant.kernels.runtime import fused_output, lowrank_hidden, quantize_pack

    if x.shape[-1] != in_features:
        raise ValueError("Input width does not match the integer projection")
    if x.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError("Native integer projections require FP16 or BF16 activations")
    native_casts = numerical_mode == "qwen"
    xq, xs = quantize_pack(x, bits=bits, smoothing=smoothing, group_size=group_size)
    hq, hs = lowrank_hidden(
        xq, xs, *parts["rtl2"], bits=bits, k=in_features, rank=rank,
        native_casts=native_casts, input_dtype=x.dtype, group_size=group_size,
    )
    output = fused_output(
        xq, xs, hq, hs, *parts["e"], *parts["l1r"],
        bits=bits, n=out_features, k=in_features, rank=rank,
        output_dtype=x.dtype, native_casts=native_casts, bias=bias, group_size=group_size,
        tile_m=output_tile_m,
    )
    return output.reshape(*x.shape[:-1], out_features)


def _shared_integer_forward(x, *, quantized, hidden, in_features, out_features,
                            rank, bits, numerical_mode, parts, bias=None, group_size=32, output_tile_m=None):
    """Consume per-call proved inputs without changing independent callers."""
    from twinquant.kernels.runtime import fused_output, lowrank_hidden

    if x.shape[-1] != in_features:
        raise ValueError("Input width does not match the integer projection")
    if x.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError("Native integer projections require FP16 or BF16 activations")
    native_casts = numerical_mode == "qwen"
    xq, xs = quantized
    if hidden is None:
        hq, hs = lowrank_hidden(
            xq, xs, *parts["rtl2"], bits=bits, k=in_features, rank=rank,
            native_casts=native_casts, input_dtype=x.dtype, group_size=group_size,
        )
    else:
        hq, hs = hidden
    output = fused_output(
        xq, xs, hq, hs, *parts["e"], *parts["l1r"],
        bits=bits, n=out_features, k=in_features, rank=rank,
        output_dtype=x.dtype, native_casts=native_casts, bias=bias, group_size=group_size,
        tile_m=output_tile_m,
    )
    return output.reshape(*x.shape[:-1], out_features)
