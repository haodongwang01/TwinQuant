"""Deployment integer forwards with straight-through training gradients.

Only backward uses floating GEMMs. It differentiates the linear map formed by
unrounded code-times-scale operands, treating activation quantization as the
identity. Weight quantizer/scale gradients remain owned by the caller's proxy.
"""

import torch

from twinquant.kernels.runtime import grouped_gemm, quantize_pack


def dequantize(codes, scales, bits, width, group_size=32):
    if bits == 4:
        values = torch.stack((codes & 15, codes >> 4), -1).flatten(1).to(torch.int8)
        values = torch.where(values >= 8, values - 16, values)
    else:
        values = codes
    return values[:, :width].float() * scales.float().repeat_interleave(group_size, -1)[:, :width]


class _IntegerLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, xq, xs, wq, ws, bits, out_features, output_dtype, group_size):
        ctx.save_for_backward(xq, xs, wq, ws)
        ctx.bits, ctx.width, ctx.group_size = bits, x.shape[-1], group_size
        ctx.input_shape, ctx.input_dtype = x.shape, x.dtype
        ctx.weight_dtype = weight.dtype if weight is not None else None
        result = grouped_gemm(
            xq, xs, wq, ws, bits=bits, n=out_features, k=ctx.width,
            output_dtype=output_dtype, group_size=group_size,
        )
        return result.reshape(*x.shape[:-1], out_features)

    @staticmethod
    def backward(ctx, gradient):
        xq, xs, wq, ws = ctx.saved_tensors
        grad = gradient.reshape(-1, gradient.shape[-1]).float()
        dx = dw = None
        if ctx.needs_input_grad[0]:
            weight = dequantize(wq, ws, ctx.bits, ctx.width, ctx.group_size)
            dx = (grad @ weight).reshape(ctx.input_shape).to(ctx.input_dtype)
        if ctx.needs_input_grad[1]:
            inputs = dequantize(xq, xs, ctx.bits, ctx.width, ctx.group_size)
            dw = (grad.T @ inputs).to(ctx.weight_dtype)
        return dx, dw, None, None, None, None, None, None, None, None


def linear(x, inputs, weights, *, bits, out_features, output_dtype, weight_proxy=None, group_size=32):
    """Use a proxy only to receive the weight quantizer's STE gradient."""
    return _IntegerLinear.apply(
        x, weight_proxy, *inputs, *weights, bits, out_features, output_dtype, group_size,
    )


def projection(x, module):
    """Differentiate a frozen packed projection without retaining dense weights."""
    bits = module.weight_bits
    native = module.numerical_mode == "qwen"
    scaled = (x.float() / module.smoothing).to(x.dtype) if module.smoothing is not None else x
    inputs = quantize_pack(scaled.detach(), bits=bits, group_size=module.group_size)
    hidden = linear(
        scaled, inputs, module.parts["rtl2"], bits=bits, group_size=module.group_size,
        out_features=module.rank, output_dtype=x.dtype if native else torch.float16,
    ).half()
    hidden_quant = quantize_pack(hidden.detach(), bits=bits, group_size=module.group_size)
    lowrank = linear(
        hidden, hidden_quant, module.parts["l1r"], bits=bits, group_size=module.group_size,
        out_features=module.out_features,
        output_dtype=torch.float16 if native else torch.float32,
    )
    residual = linear(
        scaled, inputs, module.parts["e"], bits=bits, group_size=module.group_size,
        out_features=module.out_features, output_dtype=x.dtype if native else torch.float32,
    )
    output = (lowrank.to(x.dtype) if native else lowrank) + residual
    if module.bias is not None:
        output = output + module.bias.to(output.dtype)
    return output.to(x.dtype)
