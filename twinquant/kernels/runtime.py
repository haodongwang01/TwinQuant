"""Lazy SM90 operators with explicit GS32/GS64 signed storage contracts."""

from functools import lru_cache
from .build_cache import device_capability, load_cuda_extension, require_cuda_capability
from pathlib import Path

import torch
from torch.nn import functional as F


from twinquant.kernels.layout import LAYOUT_VERSION, validate_group_size
_DTYPES = {torch.float32: 0, torch.float16: 1, torch.bfloat16: 2}


@lru_cache(maxsize=1)
def extension():
    require_cuda_capability()
    load_cuda_extension(
        "twinquant_sm90_v1",
        [Path(__file__).resolve().parent / "csrc/integer.cu"],
        "h200_int4",
    )
    return torch.ops.twinquant_sm90


@lru_cache(maxsize=1)
def extension_gs64():
    require_cuda_capability()
    load_cuda_extension(
        "twinquant_sm90_gs64_v1",
        [Path(__file__).resolve().parent / "csrc/integer_gs64.cu"],
        "h200_int4_gs64",
    )
    return torch.ops.twinquant_sm90_gs64


@lru_cache(maxsize=None)
def _device(index):
    require_cuda_capability(index)


def _ready(x, group_size=32):
    validate_group_size(group_size)
    if not x.is_cuda:
        raise ValueError("Native integer GEMM requires CUDA tensors")
    _device(x.device.index)
    return extension() if group_size == 32 else extension_gs64()


@lru_cache(maxsize=1)
def _state_extension():
    load_cuda_extension(
        "twinquant_state_v1",
        [Path(__file__).resolve().parent / "csrc/graph_state.cpp"],
        "h200_state",
        with_cuda=False,
    )
    return torch.ops.twinquant_sm90


def tensor_signature(values, *, allow_unsupported=False):
    """Exact host identity, layout and version state, with eligibility flags.

    Bits 1/2 indicate mixed devices/trainable tensors; 4/8 indicate unversioned
    tensors/unsupported storage. Training caches remain strict by default.
    Graph callers may request flags so they can fall back to ordinary eager.
    """
    state, flags = _state_extension().tensor_signature(values)
    if flags & 12 and not allow_unsupported:
        raise RuntimeError("Graph guards require versioned strided model tensors")
    return state.numpy().tobytes(), flags


def pack_codes(codes, bits=4, *, group_size=32):
    """Pack signed codes once; pad each K row to its group size with mathematical zeros."""
    if codes.ndim != 2 or codes.dtype != torch.int8 or bits not in (4, 8):
        raise ValueError("Expected a two-dimensional int8 code tensor and bits=4/8")
    validate_group_size(group_size)
    value = F.pad(codes, (0, (-codes.shape[-1]) % group_size))
    if bits == 8:
        return value.contiguous()
    unsigned = value.to(torch.uint8) & 15
    return (unsigned[:, 0::2] | (unsigned[:, 1::2] << 4)).contiguous()


def quantize_pack(x, bits=4, smoothing=None, *, group_size=32):
    """Quantize flattened rows, retaining FP16 scales before code generation."""
    from .workspace import invoke, contiguous
    return invoke(_ready(x, group_size), 'quantize_pack', (contiguous(x), smoothing, bits))


def grouped_gemm(xq, x_scales, wq, w_scales, *, bits, n, k, output_dtype,
                 tile_m=32, group_size=32):
    """Signed INT4/INT8 codes on S8 MMA, followed by ordered FP32 scaling."""
    return _ready(xq, group_size).grouped_gemm(
        xq, x_scales, wq, w_scales, bits, n, k, _DTYPES[output_dtype], tile_m
    )


def lowrank_hidden(xq, x_scales, bq, b_scales, *, bits, k, rank=64,
                   native_casts=False, input_dtype=torch.float16, group_size=32):
    """Fuse the first rank GEMM, required casts and hidden quantization."""
    from .workspace import invoke
    return invoke(_ready(xq, group_size), 'lowrank_hidden', (
        xq, x_scales, bq, b_scales, bits, rank, k,
        native_casts and input_dtype == torch.bfloat16,
    ))


def _lowrank_hidden_siblings(xq,x_scales,bq,b_scales,*,bits,k,siblings,native_casts,input_dtype,group_size):
    operators=_ready(xq,group_size)
    packed,scales=operators.lowrank_hidden_siblings(xq,x_scales,bq,b_scales,bits,siblings,k,
                                                   native_casts and input_dtype==torch.bfloat16)
    # Each branch view is contiguous and disjoint; lifetime stays within the
    # generation parent's invocation/capture. Public split_hidden remains owning.
    return tuple(zip(packed.unbind(0),scales.unbind(0),strict=True))


def _split_hidden(packed, scales, *, siblings, bits, group_size):
    """Copy concatenated rank64 hidden results into owning branch outputs."""
    operators = _ready(packed, group_size)
    # Negative dispatch would materialize values before the CUDA implementation
    # can inspect the bit. This private entry promises an unchanged raw copy.
    if packed.is_neg() or scales.is_neg():
        raise RuntimeError("Hidden split requires materialized tensor values")
    values = operators.split_hidden(packed, scales, siblings, bits)
    return tuple((values[2 * index], values[2 * index + 1]) for index in range(siblings))


def _projection_tile_m(m, n, bits, group_size):
    """SM90 tile selection from real GS32/GS64 Dense projection measurements."""
    if bits == 4 and (m <= 16 or (n <= 1024 and m <= 128)):
        return 16
    # Large output grids amortize TM64's extra per-block work. INT8 down
    # projections benefit earlier; narrow projections retain the TM32 path.
    if m >= 256 and n >= 4096 and (bits == 8 or (m >= 512 and m * n >= 4 * 1024**2)):
        # Below 2048 rows, a half-empty TM64 tail can cost another wave.
        # TM32 covers that first half with fewer redundant rows.
        if bits == 4 and m < 2048 and 0 < m % 64 <= 32:
            return 32
        # Measured GS32 INT8 small grids favor TM32 at 257..288 and
        # 385..416 rows. GS64 retains its TM64 benefit on these tails.
        if bits == 8 and group_size == 32 and m < 512 and 0 < m % 128 <= 32:
            return 32
        return 64
    return 32


def fused_output(xq, x_scales, hq, h_scales, eq, e_scales, aq, a_scales,
                 *, bits, n, k, rank=64, output_dtype=torch.float16,
                 native_casts=False, bias=None, tile_m=None, group_size=32):
    """Fuse branches; an explicit tile overrides the measured default selection."""
    if (tile_m is None and group_size == 32 and rank == 64
            and output_dtype == torch.bfloat16 and native_casts is True and bias is None):
        rows = xq.shape[0]
        large_rows = rows in (256, 512, 1024, 2048, 4096, 8192, 16384, 32768)
        prefill_tile_n = None
        if bits == 4 and large_rows:
            if (n, k) == (25600, 5120):
                prefill_tile_n = 64
            elif (n, k) == (8192, 5120):
                prefill_tile_n = 32 if rows == 256 else 64
            elif (n, k) == (5120, 8192) and rows >= 512:
                prefill_tile_n = 64
            elif (n, k) == (1024, 5120):
                prefill_tile_n = 32 if rows <= 1024 else 64
        elif bits == 8 and (n, k) == (5120, 25600) and (large_rows or rows == 128):
            prefill_tile_n = 32 if rows == 128 else 64
        if prefill_tile_n is not None and device_capability(xq.device) == (9, 0):
            _ready(xq, group_size)
            from twinquant.kernels.prefill_refused import fused_output as prefill_output
            return prefill_output(xq, x_scales, hq, h_scales, eq, e_scales, aq, a_scales,
                                  n=n, k=k, rank=rank, output_dtype=output_dtype,
                                  native_casts=native_casts, tile_m=64,
                                  tile_n=prefill_tile_n, stages=2, bits=bits)
    if tile_m is None:
        tile_m = _projection_tile_m(xq.shape[0], n, bits, group_size)
    from .workspace import invoke
    return invoke(_ready(xq, group_size), 'fused_output', (
        xq, x_scales, hq, h_scales, eq, e_scales, aq, a_scales, bias,
        bits, n, k, rank, _DTYPES[output_dtype], native_casts, tile_m,
    ), kind='tensor')
