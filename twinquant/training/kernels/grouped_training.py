"""Jagged expert GEMMs with deployment integer forward and explicit STE backward."""

import torch
from torch.nn import functional as F

from twinquant.training.kernels.autograd import dequantize
from twinquant.kernels.moe import extension


class _IntegerGrouped(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, xq, xs, wq, ws, ends, bits, output_dtype, input_chunk_rows):
        ctx.save_for_backward(xq, xs, wq, ws, ends)
        ctx.bits, ctx.width = bits, x.shape[-1]
        ctx.input_dtype = x.dtype
        ctx.weight_dtype = weight.dtype if weight is not None else None
        ctx.input_chunk_rows = input_chunk_rows
        return extension().training_linear(xq, xs, wq, ws, ends, bits, output_dtype)

    @staticmethod
    def backward(ctx, gradient):
        xq, xs, wq, ws, ends = ctx.saved_tensors
        grad = gradient.float().contiguous()
        dx = dw = None
        if ctx.needs_input_grad[0]:
            weight = dequantize(wq.flatten(0, 1), ws.flatten(0, 1),
                                ctx.bits, ctx.width).reshape(*wq.shape[:2], ctx.width)
            if ctx.input_chunk_rows:
                # Match NativeLinear's reverse autograd traversal of residual
                # chunks, including the BF16 cast before each accumulation.
                for start in reversed(range(0, grad.shape[-1], ctx.input_chunk_rows)):
                    end = start + ctx.input_chunk_rows
                    part = F.grouped_mm(grad[:, start:end].contiguous(),
                                        weight[:, start:end].contiguous(), offs=ends)
                    part = part.to(ctx.input_dtype)
                    dx = part if dx is None else dx + part
            else:
                dx = F.grouped_mm(grad, weight, offs=ends).to(ctx.input_dtype)
        if ctx.needs_input_grad[1]:
            inputs = dequantize(xq, xs, ctx.bits, ctx.width)
            dw = F.grouped_mm(grad.T, inputs, offs=ends).to(ctx.weight_dtype)
        return dx, dw, None, None, None, None, None, None, None, None


def integer_linear(inputs, x_parts, weights, ends, *, bits, output_dtype, proxy=None,
                   input_chunk_rows=0):
    return _IntegerGrouped.apply(inputs, proxy, *x_parts, *weights, ends, bits,
                                 output_dtype, input_chunk_rows)
