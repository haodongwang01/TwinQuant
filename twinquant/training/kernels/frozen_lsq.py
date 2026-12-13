"""Fused training LSQ for immutable FP32 scale masters."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _lsq(Value, Scale, Gradient, Output, Count: tl.constexpr, Width: tl.constexpr,
         RowStart: tl.constexpr, Groups: tl.constexpr, GroupSize: tl.constexpr,
         BlockRows: tl.constexpr, Lower: tl.constexpr, Upper: tl.constexpr,
         Backward: tl.constexpr, Tile: tl.constexpr):
    index = tl.program_id(0) * Tile + tl.arange(0, Tile)
    valid = index < Count
    row = (index // Width + RowStart) // BlockRows
    column = index % Width // GroupSize
    scale = tl.load(Scale + row * Groups + column, valid, other=1)
    value = tl.load(Value + index, valid, other=0)
    ratio = tl.div_rn(value, scale)
    if Backward:
        gradient = tl.load(Gradient + index, valid, other=0)
        # Match mul -> clamp backward -> div, including FP32 rounding at
        # both arithmetic boundaries. Replacing this with an STE mask differs.
        scaled = gradient * scale
        scaled = tl.where((ratio >= Lower) & (ratio <= Upper), scaled, 0.0)
        result = tl.div_rn(scaled, scale)
    else:
        clipped = tl.minimum(tl.maximum(ratio, Lower, propagate_nan=tl.PropagateNan.ALL),
                             Upper, propagate_nan=tl.PropagateNan.ALL)
        rounded = libdevice.nearbyint(clipped)
        proxy = clipped + (rounded - clipped)
        result = proxy * scale
    tl.store(Output + index, result, valid)


class _FrozenLSQ(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, scale, row_start, group, block, lower, upper):
        ctx.save_for_backward(value, scale)
        ctx.options = (row_start, group, block, lower, upper)
        output = torch.empty_like(value)
        _FrozenLSQ.launch(value, scale, value, output, ctx.options, False)
        return output

    @staticmethod
    def backward(ctx, gradient):
        value, scale = ctx.saved_tensors
        output = torch.empty_like(value)
        _FrozenLSQ.launch(value, scale, gradient.contiguous(), output, ctx.options, True)
        return output, None, None, None, None, None, None

    @staticmethod
    def launch(value, scale, gradient, output, options, backward):
        row_start, group, block, lower, upper = options
        # Layer placement can leave a different CUDA device current. Triton
        # must launch on the operand device, including during backward.
        with torch.cuda.device(value.device):
            _lsq[(triton.cdiv(value.numel(), 1024),)](
                value, scale, gradient, output, value.numel(), value.shape[1], row_start,
                scale.shape[1], group, block, lower, upper, backward, 1024,
                enable_fp_fusion=False, num_warps=4,
            )


def frozen_lsq(master, value, row_start=0):
    """Return None for unsupported semantics so callers retain native QDQ."""
    if (master.code_mode != "dynamic_lsq" or master.log_scale.requires_grad
            or master.initial_scale.requires_grad or value.dtype != torch.float32
            or not value.is_cuda or not value.is_contiguous() or not value.numel()):
        master.__dict__.pop("_moe_frozen_scale", None)
        return None
    master._value_row_range(value, row_start=row_start)
    tensors = (master.log_scale, master.initial_scale)
    if any(p.device != value.device or p.dtype != torch.float32 for p in tensors):
        master.__dict__.pop("_moe_frozen_scale", None)
        return None
    key = (tuple((id(p), p._version, p.data_ptr(), tuple(p.shape)) for p in tensors),
           value.device, master.min_multiplier, master.max_multiplier)
    cached = getattr(master, "_moe_frozen_scale", None)
    if cached is None or cached[0] != key:
        with torch.no_grad():
            scale = master.fp16_scale_ste().detach().contiguous()
        master._moe_frozen_scale = (key, scale)
    else:
        scale = cached[1]
    return _FrozenLSQ.apply(value, scale, int(row_start), master.group_size,
                            master.block_size, master.qmin, master.qmax)


def install(model):
    """Enable immutable-scale fusion only for the MoE execution backend."""
    from twinquant.training.modeling import iter_linears

    if model.config.model_type != "qwen3_moe":
        raise ValueError("The fused LSQ candidate is isolated to Qwen3 MoE")
    for _, module in iter_linears(model):
        module._moe_fused_lsq = True
