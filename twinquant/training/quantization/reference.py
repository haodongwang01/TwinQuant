"""Exact symmetric packed-reference quantization for supported bit widths (INT4 / INT8)."""

from __future__ import annotations

from dataclasses import dataclass
from math import prod
from typing import Tuple

import torch

SUPPORTED_BITS = (4, 8)
INT4_MIN = -8
INT4_MAX = 7
INT4_STORAGE_OFFSET = 8
INT4_SCALE_EPS = 1.0e-5
SCALE_EPS = INT4_SCALE_EPS


@dataclass(frozen=True)
class QuantizedReferenceTensor:
    codes: torch.Tensor
    scales: torch.Tensor
    dequantized: torch.Tensor
    shape: Tuple[int, ...]
    matrix_shape: Tuple[int, int]
    group_size: int
    block_size: int
    bits: int


@dataclass(frozen=True)
class Int4ReferenceTensor:
    """Exact tensors used by the packed symmetric INT4 representation."""

    codes: torch.Tensor
    scales: torch.Tensor
    dequantized: torch.Tensor
    shape: Tuple[int, ...]
    matrix_shape: Tuple[int, int]
    group_size: int
    block_size: int


def quant_bounds(bits: int) -> Tuple[int, int]:
    bits = int(bits)
    if bits not in SUPPORTED_BITS:
        raise ValueError(f"Packed-reference quantization supports {SUPPORTED_BITS}, got {bits}")
    return -(1 << (bits - 1)), (1 << (bits - 1)) - 1


def effective_group_size(cols: int, group_size: int) -> int:
    cols = int(cols)
    group_size = int(group_size)
    if cols <= 0:
        raise ValueError(f"Quantization requires a positive last dimension, got {cols}")
    if group_size <= 0 or group_size > cols:
        return cols
    return group_size


def effective_block_size(rows: int, block_size: int) -> int:
    rows = int(rows)
    block_size = int(block_size)
    if rows <= 0:
        raise ValueError(f"Quantization requires at least one row, got {rows}")
    if block_size <= 0:
        return 1
    return min(rows, block_size)


@torch.no_grad()
def symmetric_quant_reference(
    value: torch.Tensor,
    *,
    bits: int,
    group_size: int = -1,
    block_size: int = 1,
    output_dtype: torch.dtype | None = None,
) -> QuantizedReferenceTensor:
    """Quantize/dequantize using FP32 absmax and FP16-rounded scales.

    The FP16 cast happens deliberately before division/code rounding so code
    generation matches the packed checkpoint scales consumed by CUDA kernels.
    """
    qmin, qmax = quant_bounds(bits)
    if not torch.is_floating_point(value):
        raise TypeError(f"Quantization expects a floating tensor, got {value.dtype}")
    if value.dim() < 1:
        raise ValueError(f"Quantization expects at least one dimension, got {value.shape}")

    shape = tuple(int(item) for item in value.shape)
    cols = int(shape[-1])
    rows = int(prod(shape[:-1])) if len(shape) > 1 else 1
    if rows <= 0 or cols <= 0:
        raise ValueError(f"Quantization does not support empty tensors: {shape}")

    group_size = effective_group_size(cols, group_size)
    block_size = effective_block_size(rows, block_size)
    row_blocks = (rows + block_size - 1) // block_size
    col_groups = (cols + group_size - 1) // group_size
    rows_pad = row_blocks * block_size
    cols_pad = col_groups * group_size

    matrix = value.detach().float().reshape(rows, cols)
    if rows_pad != rows or cols_pad != cols:
        padded = matrix.new_zeros((rows_pad, cols_pad))
        padded[:rows, :cols] = matrix
    else:
        padded = matrix

    grouped = padded.reshape(row_blocks, block_size, col_groups, group_size)
    absmax = grouped.abs().amax(dim=(1, 3))
    scales = (absmax / float(qmax)).clamp(min=SCALE_EPS).to(torch.float16)
    expanded = (
        scales.float()[:, None, :, None]
        .expand(-1, block_size, -1, group_size)
        .reshape(rows_pad, cols_pad)
    )
    codes_padded = torch.round(padded / expanded).clamp(qmin, qmax).to(torch.int8)
    codes = codes_padded[:rows, :cols].reshape(shape).contiguous()
    dequantized = (codes_padded.float() * expanded)[:rows, :cols].reshape(shape)
    dequantized = dequantized.to(output_dtype or value.dtype).contiguous()
    return QuantizedReferenceTensor(
        codes=codes,
        scales=scales.contiguous(),
        dequantized=dequantized,
        shape=shape,
        matrix_shape=(rows, cols),
        group_size=group_size,
        block_size=block_size,
        bits=int(bits),
    )


def symmetric_quant_qdq(
    value: torch.Tensor,
    *,
    bits: int,
    group_size: int = -1,
    block_size: int = 1,
) -> torch.Tensor:
    return symmetric_quant_reference(
        value,
        bits=bits,
        group_size=group_size,
        block_size=block_size,
        output_dtype=value.dtype,
    ).dequantized


def symmetric_quant_ste(
    value: torch.Tensor,
    *,
    bits: int,
    group_size: int = -1,
    block_size: int = 1,
) -> torch.Tensor:
    qdq = symmetric_quant_qdq(
        value,
        bits=bits,
        group_size=group_size,
        block_size=block_size,
    )
    return value + (qdq - value).detach()


@torch.no_grad()
def symmetric_int4_reference(
    value: torch.Tensor,
    *,
    group_size: int = -1,
    block_size: int = 1,
    output_dtype: torch.dtype | None = None,
) -> Int4ReferenceTensor:
    ref = symmetric_quant_reference(
        value,
        bits=4,
        group_size=group_size,
        block_size=block_size,
        output_dtype=output_dtype,
    )
    return Int4ReferenceTensor(
        codes=ref.codes,
        scales=ref.scales,
        dequantized=ref.dequantized,
        shape=ref.shape,
        matrix_shape=ref.matrix_shape,
        group_size=ref.group_size,
        block_size=ref.block_size,
    )


def symmetric_int4_qdq(
    value: torch.Tensor,
    *,
    group_size: int = -1,
    block_size: int = 1,
) -> torch.Tensor:
    return symmetric_quant_qdq(value, bits=4, group_size=group_size, block_size=block_size)


def symmetric_int4_ste(
    value: torch.Tensor,
    *,
    group_size: int = -1,
    block_size: int = 1,
) -> torch.Tensor:
    return symmetric_quant_ste(value, bits=4, group_size=group_size, block_size=block_size)
