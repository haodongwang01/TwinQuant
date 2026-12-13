"""Training activation QDQ fusion with the original casts and identity STE."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _maximum(left, right):
    return tl.maximum(left, right, propagate_nan=tl.PropagateNan.ALL)


@triton.jit(do_not_specialize=["Count"])
def _quantize(Value, Output, Codes, Scales, Width: tl.constexpr, Groups: tl.constexpr,
              Count, Group: tl.constexpr, Lower: tl.constexpr, Upper: tl.constexpr,
              Ste: tl.constexpr, Evidence: tl.constexpr, Rows: tl.constexpr, Columns: tl.constexpr):
    group = tl.program_id(0) * Rows + tl.arange(0, Rows)
    column = (group % Groups)[:, None] * Group + tl.arange(0, Columns)[None, :]
    valid = (group < Count)[:, None] & (column < Width) & (tl.arange(0, Columns)[None, :] < Group)
    offset = (group // Groups)[:, None] * Width + column
    value = tl.load(Value + offset, valid, other=0).to(tl.float32)
    maximum = tl.reduce(tl.abs(value), 1, _maximum)
    # PyTorch's CPU-scalar divisor uses an FP32-rounded reciprocal multiply.
    # A true division differs at some subsequent FP16 scale-rounding ties.
    scale = tl.maximum(maximum * (1.0 / Upper), 1e-5, propagate_nan=tl.PropagateNan.ALL)
    scale = scale.to(tl.float16).to(tl.float32)
    rounded = libdevice.nearbyint(tl.div_rn(value, scale[:, None]))
    codes = tl.minimum(tl.maximum(rounded, Lower, propagate_nan=tl.PropagateNan.ALL),
                       Upper, propagate_nan=tl.PropagateNan.ALL).to(tl.int8)
    dtype = Value.dtype.element_ty
    quantized = (codes.to(tl.float32) * scale[:, None]).to(dtype).to(tl.float32)
    if Ste:
        # BF16/FP16 subtraction and addition are separate reference boundaries.
        delta = (quantized - value).to(dtype).to(tl.float32)
        quantized = value + delta
    tl.store(Output + offset, quantized.to(dtype), valid)
    if Evidence:
        tl.store(Codes + offset, codes, valid)
        tl.store(Scales + group, scale.to(tl.float16), group < Count)


def launch(value, bits, group_size, ste, *, evidence=False):
    width = value.shape[-1]
    group = width if group_size <= 0 or group_size > width else group_size
    groups, rows = triton.cdiv(width, group), value.numel() // width
    output = torch.empty_like(value)
    codes = torch.empty_like(value, dtype=torch.int8) if evidence else output
    scales = torch.empty((rows, groups), device=value.device, dtype=torch.float16) if evidence else output
    columns = triton.next_power_of_2(group)
    block_rows = max(1, min(16, 1024 // columns))
    with torch.cuda.device(value.device):
        _quantize[(triton.cdiv(rows * groups, block_rows),)](
            value, output, codes, scales, width, groups, rows * groups, group,
            -(1 << (bits - 1)), (1 << (bits - 1)) - 1, ste, evidence, block_rows, columns,
            num_warps=4, enable_fp_fusion=False,
        )
    return (output, codes, scales) if evidence else output


class _STE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, bits, group_size):
        return launch(value, bits, group_size, True)

    @staticmethod
    def backward(ctx, gradient):
        return gradient, None, None


def activation_qdq(value, bits, group_size, ste):
    if (not value.is_cuda or not value.is_contiguous() or not value.numel()
            or bits not in (4, 8) or value.dtype not in (torch.float16, torch.bfloat16, torch.float32)
            or value.shape[-1] > 8192):
        return None
    return _STE.apply(value, bits, group_size) if ste else launch(value, bits, group_size, False)


def install(model):
    from twinquant.training.modeling import iter_linears

    if model.config.model_type != "qwen3_moe":
        raise ValueError("Activation QDQ fusion requires the MoE training backend")
    for _, module in iter_linears(model):
        module._moe_activation_qdq = True
