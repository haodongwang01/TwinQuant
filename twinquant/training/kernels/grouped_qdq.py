"""Grouped floating training GEMMs for canonical QDQ operands.

This is deliberately separate from the promoted integer inference backend.
Inputs retain their native BF16/FP16 dtype in forward and backward.
"""

import torch
from torch.nn import functional as F


def _forward(inputs, weights, ends):
    if inputs.dtype == torch.float16:
        from twinquant.kernels.grouped_fp16 import grouped_fp16

        return grouped_fp16(inputs, weights, ends)
    # The installed BF16 implementation requires a final sentinel row.
    padded = F.pad(inputs, (0, 0, 0, 1))
    return F.grouped_mm(padded, weights, offs=ends)[:inputs.shape[0]]


class _GroupedLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, weights, ends, counts):
        ctx.save_for_backward(inputs, weights, ends)
        ctx.counts = counts
        return _forward(inputs, weights.transpose(-1, -2), ends)

    @staticmethod
    def backward(ctx, gradient):
        inputs, weights, ends = ctx.saved_tensors
        dx = dw = None
        if ctx.needs_input_grad[0]:
            dx = _forward(gradient.contiguous(), weights.contiguous(), ends)
        if ctx.needs_input_grad[1]:
            if ctx.counts is None:
                padded = F.pad(gradient.contiguous(), (0, 0, 0, 1))
                source = F.pad(inputs, (0, 0, 0, 1))
                dw = F.grouped_mm(padded.T, source, offs=ends)
            else:
                # Retain native per-expert dW reduction and strides for the
                # strict gradient gate on long, unevenly routed sequences.
                pieces, offset = [], 0
                for index, count in enumerate(ctx.counts):
                    stop = offset + count
                    pieces.append(gradient[offset:stop].T @ inputs[offset:stop]
                                  if count else torch.zeros_like(weights[index]))
                    offset = stop
                dw = torch.stack(pieces)
        return dx, dw, None, None


def grouped_linear(inputs, weights, ends, counts=None):
    """One linear operation per expert; caller retains residual chunk boundaries."""
    if inputs.dtype != weights.dtype or inputs.device != weights.device:
        raise ValueError("Grouped QDQ GEMMs require matching operand dtype and device")
    return _GroupedLinear.apply(inputs, weights, ends, counts)
