"""Attach and optionally pre-calibrate attention/MLP input SmoothScales."""

import weakref
import torch
from torch.utils._pytree import tree_map
from twinquant.training.modeling import InputScale, iter_linears


def enable_o_input_scale(model):
    """Opt-in structure; old prepared models remain byte-compatible by default."""
    for layer in model.model.layers:
        module = layer.self_attn.o_proj
        if not hasattr(layer, "smooth_o"):
            layer.smooth_o = InputScale(module.in_features, module.L1.device).requires_grad_(False)
        object.__setattr__(module, "_smooth_ref", weakref.ref(layer.smooth_o))
        module._clear_training_cache()
    model.config.o_input_scale = True


@torch.no_grad()
def calibrate_layer_smooth(layer, samples, device, *, alpha=0.5, min_scale=0.5, max_scale=2.0):
    """Data-driven SmoothQuant initialization in rotated native coordinates before GPTQ."""
    if not 0.0 <= alpha <= 1.0 or not 0.0 < min_scale <= 1.0 <= max_scale:
        raise ValueError("Invalid pre-GPTQ smooth calibration parameters")
    groups = {}
    for _, module in iter_linears(layer):
        if module.packed_weight_bits != 4 or module.weight_coordinates != "native":
            continue
        owner = module._smooth_ref() if module._smooth_ref else None
        if owner is not None:
            groups.setdefault(id(owner), [owner, []])[1].append(module)
    if not groups:
        return {}
    act_max = {
        key: torch.zeros(owner.log_delta.shape[0], device=device, dtype=torch.float32)
        for key, (owner, _) in groups.items()
    }
    handles = []
    for key, (_, modules) in groups.items():
        first = modules[0]

        def capture(_mod, args, key=key):
            x = args[0].detach().float().abs().reshape(-1, act_max[key].shape[0]).amax(dim=0)
            torch.maximum(act_max[key], x, out=act_max[key])

        handles.append(first.register_forward_pre_hook(capture))

    def move(value):
        return tree_map(lambda item: item.to(device) if torch.is_tensor(item) else item, value)

    previous = [(m, m._force_identity_qdq) for _, m in iter_linears(layer)]
    for _, m in iter_linears(layer):
        m._force_identity_qdq = True
    try:
        for args, kwargs in samples:
            layer(*move(args), **move(kwargs))
    finally:
        for handle in handles:
            handle.remove()
        for m, old in previous:
            m._force_identity_qdq = old
    stats = {}
    for key, (owner, modules) in groups.items():
        width = owner.log_delta.shape[0]
        w_max = torch.zeros(width, device=device, dtype=torch.float32)
        for module in modules:
            a, b = module.factors()
            for start in range(0, module.out_features, module.residual_chunk_rows):
                end = min(start + module.residual_chunk_rows, module.out_features)
                dense = a[start:end].float() @ b.float() + module.residual_rows(start, end).float()
                torch.maximum(w_max, dense.abs().amax(dim=0), out=w_max)
        a_clamped = act_max[key].clamp_min(1e-5)
        w_clamped = w_max.clamp_min(1e-5)
        scale = a_clamped.pow(alpha) / w_clamped.pow(1.0 - alpha)
        scale = scale / scale.log().mean().exp().clamp_min(1e-5)
        scale = scale.clamp(min_scale, max_scale)
        owner.log_delta.copy_(scale.log().to(owner.log_delta.device, dtype=owner.log_delta.dtype))
        for module in modules:
            module._clear_training_cache()
        stats[id(owner)] = {"min": float(scale.min()), "max": float(scale.max())}
    return stats
