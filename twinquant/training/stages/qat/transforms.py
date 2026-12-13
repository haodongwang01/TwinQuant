"""Trainable Q/S/D, weight log_scale, and low-rank L1/L2 transform lifecycle."""

from __future__ import annotations

import math

import torch
from torch import nn

from twinquant.training.modeling.cache import clear_training_caches
from twinquant.training.modeling.linear import iter_linears
from twinquant.training.stages.gptq.rank_training import cayley_step
from twinquant.training.stages.gptq.smooth import enable_o_input_scale


class EffectiveTransform:
    """Unregistered, immutable source references; initialize on the training device."""

    @torch.no_grad()
    def __init__(self, module, *, track_lowrank=False):
        if module.weight_coordinates != "effective" or module.packed_weight_bits != 4:
            raise ValueError("Live transforms require effective W4 projections")
        self.r0 = module.R.R().detach().clone()
        self.r0_inverse = torch.linalg.inv(self.r0)
        self.s0 = module.R.S().detach().clone()
        owner = module._smooth_ref() if module._smooth_ref else None
        self.d0 = owner().detach().clone() if owner is not None else None
        self.log_d0 = owner.log_delta.detach().clone() if owner is not None else None
        self.l1_0 = module.L1.detach().clone() if track_lowrank else None
        self.l2_0 = module.L2.detach().clone() if track_lowrank else None

    def ratio(self, scale):
        if self.d0 is None:
            return None
        if scale is None or scale.device != self.d0.device:
            raise ValueError("Live transform moved or lost its input scale; recreate from source")
        return scale / self.d0

    def factors(self, module, scale):
        r = module.R.R()
        if r.device != self.r0.device:
            raise ValueError("Recreate live transforms from source after a device move")
        # Exactly I at step zero, including on GPU. inv(R0) @ R0 is not
        # necessarily bitwise I and could change a quantization code.
        t = torch.eye(module.rank, device=r.device, dtype=r.dtype) + self.r0_inverse @ (r - self.r0)
        a, b = module.L1 @ t, torch.linalg.solve(t, module.L2)
        ratio = self.ratio(scale)
        return a, b if ratio is None else b * ratio[None, :]


def attach_transforms(model, *, trainable_scales=False, trainable_lowrank=False):
    if any(p.requires_grad for p in model.parameters()):
        raise ValueError("Attach live transforms to a frozen source before loading training deltas")
    if any(getattr(m, "_qat_transform", None) is not None for _, m in iter_linears(model)):
        raise ValueError("Live transform source has already been captured")
    if any(m.weight_coordinates != "effective" for _, m in iter_linears(model)):
        raise ValueError("Transform QAT starts from effective GPTQ weights")
    enable_o_input_scale(model)
    model._qat_trainable_scales = bool(trainable_scales)
    model._qat_trainable_lowrank = bool(trainable_lowrank)
    for _, module in iter_linears(model):
        if module.packed_weight_bits == 4:
            module._qat_transform = EffectiveTransform(
                module, track_lowrank=bool(trainable_lowrank)
            )
    clear_training_caches(model)


def transform_parameters(model):
    names = {
        f"{name}.R.{part}"
        for name, m in iter_linears(model)
        if m.packed_weight_bits == 4
        for part in ("Q", "A", "log_alpha")
    }
    if getattr(model, "_qat_trainable_scales", False):
        names.update(
            f"{name}._v12_weight_scale_masters.{part}.log_scale"
            for name, m in iter_linears(model)
            if m.packed_weight_bits < 16 and hasattr(m, "_v12_weight_scale_masters")
            for part in m._v12_weight_scale_masters
        )
    if getattr(model, "_qat_trainable_lowrank", False):
        names.update(
            f"{name}.{part}"
            for name, m in iter_linears(model)
            if m.packed_weight_bits == 4
            for part in ("L1", "L2")
        )
    return {
        name: p
        for name, p in model.named_parameters()
        if name in names or name.endswith(".log_delta")
    }


def transform_state(model):
    return {name: p.detach().cpu().clone() for name, p in transform_parameters(model).items()}


@torch.no_grad()
def restore_transforms(model, state):
    parameters = transform_parameters(model)
    if set(parameters) != set(state):
        raise ValueError("Training transform whitelist changed")
    for name, p in parameters.items():
        if p.shape != state[name].shape:
            raise ValueError("Training transform shape changed: " + name)
        p.copy_(state[name])
    clear_training_caches(model)


def configure_window(model, arm, start, config):
    if arm not in ("d_only", "qsd") or not 0 <= start < len(model.model.layers):
        raise ValueError("Invalid arm or window")
    if getattr(model, "_qat_trainable_scales", False) != config.trainable_scales:
        raise ValueError("Model trainable_scales attachment disagrees with training config")
    if getattr(model, "_qat_trainable_lowrank", False) != config.trainable_lowrank:
        raise ValueError("Model trainable_lowrank attachment disagrees with training config")
    model.requires_grad_(False)
    selected = []
    for i in range(start, min(start + config.window_size, len(model.model.layers))):
        layer = model.model.layers[i]
        for _, module in iter_linears(layer):
            if config.trainable_scales and module.packed_weight_bits < 16:
                for master in module._v12_weight_scale_masters.values():
                    master.log_scale.requires_grad_(True)
            if module.packed_weight_bits != 4:
                continue
            if getattr(module, "_qat_transform", None) is None:
                raise ValueError("Missing immutable transform source")
            if arm == "qsd":
                module.R.requires_grad_(True)
            if module._smooth_ref:
                module._smooth_ref().requires_grad_(True)
            if config.trainable_lowrank:
                module.L1.requires_grad_(True)
                module.L2.requires_grad_(True)
        selected.extend(
            (f"model.layers.{i}.{n}", p) for n, p in layer.named_parameters() if p.requires_grad
        )
    allowed = transform_parameters(model)
    if not selected or any(n not in allowed or p.dtype != torch.float32 for n, p in selected):
        raise ValueError("Invalid transform-only FP32 trainable whitelist")
    clear_training_caches(model)
    return dict(selected)


def build_optimizer(parameters, config, *, lr_scale=1.0):
    groups = []
    for suffix, lr in (
        (".A", config.s_lr),
        (".log_alpha", config.alpha_lr),
        (".log_delta", config.d_lr),
        (".log_scale", config.scale_lr),
        (".L1", config.lowrank_lr),
        (".L2", config.lowrank_lr),
    ):
        params = [p for name, p in parameters.items() if name.endswith(suffix)]
        if params:
            groups.append({"params": params, "lr": lr * lr_scale})
    return torch.optim.Adam(groups)


@torch.no_grad()
def update_transforms(model, parameters, optimizer, step, config, *, total_steps=None, lr_scale=1.0):
    sparse = model.config.model_type == "qwen3_moe"
    if any(
        (p.grad is None and not (sparse and ".mlp.experts." in name))
        or (p.grad is not None and not torch.isfinite(p.grad).all())
        for name, p in parameters.items()
    ):
        raise FloatingPointError("Missing or nonfinite transform gradient")
    steps = total_steps if total_steps is not None else config.steps
    eta = lr_scale * (
        config.q_end + 0.5 * (config.q_start - config.q_end) * (
            1 + math.cos(math.pi * (step - 1) / max(1, steps - 1))
        )
    )
    q_steps = []
    for name, p in parameters.items():
        if name.endswith(".Q") and p.grad is not None:
            q_steps.append(cayley_step(p, p.grad, eta)["q_relative_step"])
    optimizer.step()
    for name, p in parameters.items():
        if name.endswith(".log_delta"):
            p.clamp_(-math.log(4), math.log(4))
    if config.trainable_scales:
        for _, m in iter_linears(model):
            if m.packed_weight_bits >= 16:
                continue
            for master in m._v12_weight_scale_masters.values():
                if master.log_scale.requires_grad:
                    master.clamp_()
    validate_transforms(model)
    return {"maximum_q_relative_step": max(q_steps, default=0.0)}


@torch.no_grad()
def validate_transforms(model):
    worst_condition, worst_orthogonality = 0.0, 0.0
    for _, m in iter_linears(model):
        if not any(p.requires_grad for p in m.R.parameters()):
            continue
        q, s = m.R.Q.double(), m.R.S().double()
        eye = torch.eye(m.rank, device=q.device, dtype=q.dtype)
        error = float((q.T @ q - eye).norm() / eye.norm())
        condition = float(torch.linalg.cond(q @ s))
        if (
            not math.isfinite(condition)
            or condition > 10
            or not math.isfinite(error)
            or error > 1e-5
        ):
            raise FloatingPointError(f"Invalid transform: condition={condition}, Q error={error}")
        worst_condition, worst_orthogonality = max(worst_condition, condition), max(
            worst_orthogonality, error
        )
    if any(not torch.isfinite(p).all() for p in transform_parameters(model).values()):
        raise FloatingPointError("Nonfinite transform parameter")
    return {
        "maximum_condition": worst_condition,
        "maximum_q_orthogonality_error": worst_orthogonality,
    }


@torch.no_grad()
def materialize_transforms(model):
    """Fold once for normal evaluation; leave all GPTQ scales exactly unchanged."""
    model.requires_grad_(False)
    for _, m in iter_linears(model):
        source = getattr(m, "_qat_transform", None)
        if source is None:
            continue
        scale = m._smooth_ref()() if m._smooth_ref else None
        a, b = source.factors(m, scale)
        # Materialize the residual in chunks before overwriting either factor.
        ratio = source.ratio(scale)
        if ratio is not None:
            for start in range(0, m.out_features, m.residual_chunk_rows):
                m.weight[start : start + m.residual_chunk_rows].mul_(ratio[None, :])
        # Preserve the live factor layout. solve() produces column-major L2;
        # copying into a row-major parameter can select a different BF16 GEMM
        # at export and perturb activation quantization thresholds.
        m.L1.data = a.detach()
        m.L2.data = b.detach()
        del m._qat_transform
    model.config.preserve_qat_factor_layout = True
    clear_training_caches(model)
    return model.eval()
