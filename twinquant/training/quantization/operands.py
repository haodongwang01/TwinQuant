"""Pack current training projections into the shared integer operand contract."""

import torch
from torch.nn import functional as F
from twinquant.kernels.projection import PackedProjection


def sequence_linear(x, weight, lengths=None):
    if lengths is None or len(lengths) == 1:
        return F.linear(x, weight)
    parts = [
        F.pad(F.linear(x[i : i + 1, :n], weight), (0, 0, 0, x.shape[1] - n))
        for i, n in enumerate(lengths)
    ]
    return torch.cat(parts)


def sequence_addmm_(out, x, weight, lengths=None):
    if lengths is None or len(lengths) == 1:
        out.reshape(-1, out.shape[-1]).addmm_(x.reshape(-1, x.shape[-1]), weight.t())
    else:
        for i, n in enumerate(lengths):
            out[i, :n].addmm_(x[i, :n], weight.t())


def check_group_contract(module):
    groups = (
        module.train_act_groupsize,
        module.train_hidden_groupsize,
        module.packed_lowrank_group_size,
        module.packed_residual_group_size,
    )
    blocks = (module.packed_lowrank_block_size, module.packed_residual_block_size)
    bits = module.packed_weight_bits
    if module.train_act_bits != bits or not module.use_learned_scales:
        raise ValueError("Integer export requires the learned W4A4 or W8A8 contract")
    if module._force_identity_qdq:
        raise ValueError("Cannot export a projection with quantization disabled")
    if (
        bits not in (4, 8)
        or groups[0] not in (32, 64) or any(g != groups[0] for g in groups)
        or any(b != 1 for b in blocks)
    ):
        raise ValueError("Integer export requires uniform GS32/GS64 and one scale per row")
    return bits


@torch.no_grad()
def pack_projection(module):
    """Export effective factors and residual codes, including checkpoint deltas."""
    from twinquant.kernels.runtime import pack_codes

    bits = check_group_contract(module)
    group_size = module.train_act_groupsize
    masters = getattr(module, "_v12_weight_scale_masters", None)
    if masters is None or set(masters) != {"l1r", "rtl2", "e"}:
        raise ValueError("Native conversion requires all three learned scale masters")
    scale = module._smooth_ref()() if module._smooth_ref else None
    a, b = module.factors(scale)
    parts = {}
    for part, value in (("l1r", a), ("rtl2", b), ("e", None)):
        master = masters[part]
        columns = module.rank if part == "l1r" else module.in_features
        if master.bits != bits or master.group_size != min(group_size, columns) or master.block_size != 1:
            raise ValueError(f"Scale master contract disagrees for {part}")
        scales = master.exported_scales()
        rows = module.out_features if part != "rtl2" else module.rank
        columns = module.rank if part == "l1r" else module.in_features
        packed = torch.empty(
            (rows, ((columns + group_size - 1) // group_size) * group_size * bits // 8),
            dtype=torch.uint8 if bits == 4 else torch.int8,
            device=scales.device,
        )
        for start in range(0, rows, module.residual_chunk_rows):
            end = min(rows, start + module.residual_chunk_rows)
            if master.code_mode == "fixed":
                codes = master._row_codes(
                    row_start=start, row_end=end, device=scales.device
                ).to(torch.int8)
            elif master.code_mode == "dynamic_lsq":
                effective = (
                    module.residual_rows(start, end, scale)
                    if part == "e"
                    else value[start:end]
                )
                codes = master._codes_from_scale(
                    effective, scales.float(), row_start=start
                )
            else:
                raise ValueError(f"Unsupported learned code mode: {master.code_mode}")
            packed[start:end].copy_(pack_codes(codes, bits=bits, group_size=group_size))
        parts[part] = packed, scales
    return PackedProjection(
        module.in_features,
        module.out_features,
        module.rank,
        bits=bits,
        numerical_mode=getattr(module, "numerical_mode", "qwen"),
        parts=parts,
        smoothing=scale,
        bias=module.bias,
        group_size=group_size,
    )


