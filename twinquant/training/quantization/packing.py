"""Packed storage helpers for symmetric INT4 and INT8 tensors."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch

from twinquant.training.quantization.reference import (
    INT4_STORAGE_OFFSET,
    effective_block_size,
    effective_group_size,
    quant_bounds,
    symmetric_quant_reference,
)


@dataclass(frozen=True)
class PackedQuantizedTensor:
    qweight: torch.Tensor
    scales: torch.Tensor
    shape: Tuple[int, int]
    group_size: int
    block_size: int
    bits: int


@dataclass(frozen=True)
class PackedInt4Tensor:
    qweight: torch.Tensor
    scales: torch.Tensor
    shape: Tuple[int, int]
    group_size: int
    block_size: int


def _pack_uint4(q_u4: torch.Tensor) -> torch.Tensor:
    if q_u4.dtype != torch.uint8:
        q_u4 = q_u4.to(torch.uint8)
    rows, cols = q_u4.shape
    if cols % 2 != 0:
        pad = torch.full((rows, 1), INT4_STORAGE_OFFSET, dtype=torch.uint8, device=q_u4.device)
        q_u4 = torch.cat([q_u4, pad], dim=1)
    return ((q_u4[:, 0::2]) | (q_u4[:, 1::2] << 4)).contiguous()


def unpack_int4(qweight: torch.Tensor, shape: Tuple[int, int]) -> torch.Tensor:
    rows, cols = int(shape[0]), int(shape[1])
    if qweight.dim() != 2:
        raise ValueError(f"Packed INT4 tensor must be 2D, got shape={tuple(qweight.shape)}")
    expected_cols = (cols + 1) // 2
    if int(qweight.shape[0]) != rows or int(qweight.shape[1]) != expected_cols:
        raise ValueError(
            f"Packed INT4 shape mismatch: packed={tuple(qweight.shape)}, original={(rows, cols)}"
        )
    q_u4 = torch.empty((rows, expected_cols * 2), dtype=torch.uint8, device=qweight.device)
    q_u4[:, 0::2] = qweight & 0x0F
    q_u4[:, 1::2] = (qweight >> 4) & 0x0F
    return q_u4[:, :cols].to(torch.int16) - INT4_STORAGE_OFFSET


def _expand_scales(
    scales: torch.Tensor,
    *,
    rows: int,
    cols: int,
    group_size: int,
    block_size: int,
    row_start: int = 0,
    row_end: int | None = None,
) -> torch.Tensor:
    row_end = rows if row_end is None else int(row_end)
    row_start = int(row_start)
    if row_start < 0 or row_end < row_start or row_end > rows:
        raise ValueError(f"Invalid row slice [{row_start}, {row_end}) for rows={rows}")
    group = effective_group_size(cols, group_size)
    block = effective_block_size(rows, block_size)
    row_ids = torch.arange(row_start, row_end, device=scales.device)
    scale_rows = scales.float().index_select(0, row_ids // block)
    return scale_rows.repeat_interleave(group, dim=1)[:, :cols]


@torch.no_grad()
def pack_symmetric_int4(
    weight: torch.Tensor,
    *,
    group_size: int = -1,
    block_size: int = -1,
    scale_dtype: torch.dtype = torch.float16,
) -> PackedInt4Tensor:
    packed = pack_symmetric_quant(
        weight, bits=4, group_size=group_size, block_size=block_size, scale_dtype=scale_dtype
    )
    return PackedInt4Tensor(
        qweight=packed.qweight,
        scales=packed.scales,
        shape=packed.shape,
        group_size=packed.group_size,
        block_size=packed.block_size,
    )


@torch.no_grad()
def pack_symmetric_quant(
    weight: torch.Tensor,
    *,
    bits: int,
    group_size: int = -1,
    block_size: int = -1,
    scale_dtype: torch.dtype = torch.float16,
) -> PackedQuantizedTensor:
    bits = int(bits)
    quant_bounds(bits)
    if scale_dtype != torch.float16:
        raise ValueError(f"Packed scales must be FP16, got {scale_dtype}")
    if weight.dim() != 2:
        raise ValueError(f"INT{bits} packing expects a 2-D tensor, got {weight.shape}")
    reference = symmetric_quant_reference(
        weight,
        bits=bits,
        group_size=group_size,
        block_size=block_size,
        output_dtype=weight.dtype,
    )
    if bits == 4:
        q_u4 = (reference.codes.to(torch.int16) + INT4_STORAGE_OFFSET).to(torch.uint8)
        qweight = _pack_uint4(q_u4).cpu()
    else:
        qweight = reference.codes.detach().cpu().to(torch.int8).contiguous()
    return PackedQuantizedTensor(
        qweight=qweight,
        scales=reference.scales.detach().cpu().contiguous(),
        shape=tuple(int(item) for item in reference.matrix_shape),
        group_size=int(reference.group_size),
        block_size=int(reference.block_size),
        bits=bits,
    )


def dequantize_packed_quant_rows(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    *,
    bits: int,
    shape: Tuple[int, int],
    group_size: int,
    block_size: int,
    row_start: int,
    row_end: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    bits = int(bits)
    quant_bounds(bits)
    rows, cols = int(shape[0]), int(shape[1])
    row_start, row_end = int(row_start), int(row_end)
    if bits == 4:
        q = unpack_int4(qweight[row_start:row_end, :], (row_end - row_start, cols)).float()
    else:
        if qweight.dtype != torch.int8 or tuple(qweight.shape) != (rows, cols):
            raise ValueError(
                f"Packed INT8 shape/dtype mismatch: {qweight.dtype} {tuple(qweight.shape)}"
            )
        q = qweight[row_start:row_end].float()
    expanded = _expand_scales(
        scales.to(device=q.device),
        rows=rows,
        cols=cols,
        group_size=group_size,
        block_size=block_size,
        row_start=row_start,
        row_end=row_end,
    )
    return (q * expanded).to(dtype=dtype)


def dequantize_packed_quant(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    *,
    bits: int,
    shape: Tuple[int, int],
    group_size: int,
    block_size: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    rows = int(shape[0])
    return dequantize_packed_quant_rows(
        qweight,
        scales,
        bits=bits,
        shape=shape,
        group_size=group_size,
        block_size=block_size,
        row_start=0,
        row_end=rows,
        dtype=dtype,
    )


def dequantize_packed_int4(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    *,
    shape: Tuple[int, int],
    group_size: int,
    block_size: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    return dequantize_packed_quant(
        qweight, scales, bits=4, shape=shape, group_size=group_size, block_size=block_size, dtype=dtype
    )


def dequantize_packed_int4_rows(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    *,
    shape: Tuple[int, int],
    group_size: int,
    block_size: int,
    row_start: int,
    row_end: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    return dequantize_packed_quant_rows(
        qweight,
        scales,
        bits=4,
        shape=shape,
        group_size=group_size,
        block_size=block_size,
        row_start=row_start,
        row_end=row_end,
        dtype=dtype,
    )
