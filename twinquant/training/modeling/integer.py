"""Final QAT using the deployment grouped integer forward arithmetic."""

import torch

from twinquant.training.kernels.autograd import linear
from twinquant.kernels.runtime import pack_codes, quantize_pack


def configure_arithmetic(model, arithmetic):
    from twinquant.training.modeling.linear import iter_linears

    if arithmetic not in ("qdq", "integer"):
        raise ValueError("QAT arithmetic must be qdq or integer")
    model.config.qat_arithmetic = arithmetic
    for _, module in iter_linears(model):
        module._clear_training_cache()
        module.qat_arithmetic = arithmetic


def weight_operand(module, value, part, start=0):
    """Share the export code/scale contract and retain the existing LSQ proxy."""
    master = module._v12_weight_scale_masters[part]
    proxy = module.quantize(value, part, start)
    with torch.no_grad():
        scales = master.exported_scales()
        end = start + value.shape[0]
        if master.code_mode == "fixed":
            codes = master._row_codes(row_start=start, row_end=end, device=value.device).to(torch.int8)
        elif master.code_mode == "dynamic_lsq":
            codes = master._codes_from_scale(value.detach(), scales.float(), row_start=start)
        else:
            raise ValueError(f"Unsupported integer QAT code mode: {master.code_mode}")
        packed = pack_codes(codes, bits=module.packed_weight_bits, group_size=module.train_act_groupsize)
    return proxy, (packed, scales[start:end].contiguous())


def forward(module, x):
    from twinquant.training.quantization.operands import check_group_contract

    bits = check_group_contract(module)
    if module.collect_factor_loss or module.collect_branch_loss:
        raise ValueError("Integer QAT requires final Q/S/D objectives, without rotation auxiliary losses")
    if x.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError("Integer QAT requires FP16 or BF16 activations")
    scale = module._smooth_ref()() if module._smooth_ref else None
    scaled = (x.float() / scale).to(x.dtype) if scale is not None else x
    inputs = quantize_pack(scaled.detach(), bits=bits, group_size=module.train_act_groupsize)
    a, b = module.factors(scale)
    native = getattr(module, "numerical_mode", "qwen") == "qwen"
    aq, a_parts = weight_operand(module, a, "l1r")
    bq, b_parts = weight_operand(module, b, "rtl2")
    hidden = linear(
        scaled, inputs, b_parts, bits=bits, group_size=module.train_act_groupsize, out_features=module.rank,
        output_dtype=x.dtype if native else torch.float16, weight_proxy=bq,
    ).half()
    h_parts = quantize_pack(hidden.detach(), bits=bits, group_size=module.train_hidden_groupsize)
    output = linear(
        hidden, h_parts, a_parts, bits=bits, group_size=module.train_act_groupsize, out_features=module.out_features,
        output_dtype=torch.float16 if native else torch.float32, weight_proxy=aq,
    )
    if native:
        output = output.to(x.dtype)
    chunks = []
    for start in range(0, module.out_features, module.residual_chunk_rows):
        end = min(start + module.residual_chunk_rows, module.out_features)
        eq, e_parts = weight_operand(module, module.residual_rows(start, end, scale), "e", start)
        chunks.append(linear(
            scaled, inputs, e_parts, bits=bits, group_size=module.train_act_groupsize, out_features=end - start,
            output_dtype=x.dtype if native else torch.float32, weight_proxy=eq,
        ))
    result = output + torch.cat(chunks, -1)
    if module.bias is not None:
        result = result + module.bias.to(result.dtype)
    return result.to(x.dtype)
