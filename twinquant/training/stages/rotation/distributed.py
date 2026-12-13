"""Training parameter scopes, FSDP2 and gradient synchronization."""

from __future__ import annotations
import os
from datetime import timedelta
import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor
from twinquant.training.modeling.linear import iter_linears


def world_size():
    return dist.get_world_size() if dist.is_initialized() else 1


def rank():
    return dist.get_rank() if dist.is_initialized() else 0


def barrier():
    if dist.is_initialized():
        dist.barrier()


def initialize_distributed():
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    device = torch.device("cuda", local_rank) if torch.cuda.is_available() else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if int(os.environ.get("WORLD_SIZE", 1)) > 1 and not dist.is_initialized():
        dist.init_process_group("nccl", timeout=timedelta(hours=24), device_id=device)
    if world_size() not in (1, 2):
        raise ValueError("Qwen training supports one GPU or two FSDP2 ranks")
    return device


def rotation_name(name):
    return name.startswith("R1.") or ".R2." in name or ".R." in name


def configure_trainables(model, stage, *, rotation_options=None):
    """Freeze the base weights and optionally enable rotation parameters."""
    if stage != "frozen" and any(
        getattr(m, "weight_coordinates", "native") == "effective" for _, m in iter_linears(model)
    ):
        raise ValueError("Effective weights support frozen calibration/evaluation only")
    if stage not in ("frozen", "rotate"):
        raise ValueError("Only frozen and rotate parameter scopes are supported")
    s_lr = getattr(rotation_options, "rotation_s_lr", 2.0e-4)
    alpha_lr = getattr(rotation_options, "rotation_alpha_lr", 5.0e-5)
    q_lr = getattr(rotation_options, "rotation_q_lr", 1.0e-4)
    global_lr = getattr(rotation_options, "rotation_global_lr", 5.0e-5)
    model.requires_grad_(False)
    rates = {}
    for name, parameter in model.named_parameters():
        if stage != "rotate" or not rotation_name(name):
            continue
        if name.endswith(".A"):
            rate = s_lr
        elif name.endswith(".log_alpha"):
            rate = alpha_lr
        elif ".R." in name:
            rate = q_lr
        else:
            rate = global_lr
        if parameter.dtype != torch.float32:
            raise TypeError(f"Trainable master must be FP32: {name}")
        parameter.requires_grad_(True)
        rates[name] = rate
    for _, module in iter_linears(model):
        module.use_learned_scales = True
    if stage == "rotate" and not rates:
        raise ValueError("Empty rotation parameter set")
    return rates


def shard_model(model, device):
    if world_size() == 1:
        return model.to(device)
    from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy

    replicas = {p for name, p in model.named_parameters() if rotation_name(name)}
    # The residual/factor/scale masters retain FP32 precision; individual
    # Matmuls explicitly cast to activation BF16 in NativeLinear.forward.
    policy = MixedPrecisionPolicy()
    model.R1.to(device)
    for index, layer in enumerate(model.model.layers):
        layer.to(device)
        fully_shard(layer, ignored_params=replicas, mp_policy=policy, reshard_after_forward=True)
        if model.config.model_type == "qwen3_moe" and rank() == 0 and (index + 1) % 8 == 0:
            print(f"FSDP placement: layer {index + 1}/{len(model.model.layers)}", flush=True)
    model.model.embed_tokens.to(device)
    model.model.norm.to(device)
    model.model.rotary_emb.to(device)
    model.lm_head.to(device)
    fully_shard(model, ignored_params=replicas, mp_policy=policy, reshard_after_forward=True)
    return model


def build_optimizers(model, rates, multiplier=1.0):
    from twinquant.training.rotations.optimizers import SGDG

    stiefel, euclidean = [], []
    for name, parameter in model.named_parameters():
        if name not in rates:
            continue
        group = {"params": [parameter], "lr": rates[name] * multiplier}
        if rotation_name(name) and name.endswith((".weight", ".Q")):
            stiefel.append(group)
        else:
            euclidean.append(group)
    if model.config.model_type == "qwen3_moe":
        # Optimizer.add_param_group checks all existing groups for duplicates.
        # Thousands of one-parameter expert groups make initialization quadratic.
        # Group equal learning rates while keeping each parameter's own state.
        def coalesce(groups):
            by_rate = {}
            for group in groups:
                by_rate.setdefault(group["lr"], []).extend(group["params"])
            return [{"params": parameters, "lr": rate} for rate, parameters in by_rate.items()]

        stiefel, euclidean = coalesce(stiefel), coalesce(euclidean)
    result = []
    if stiefel:
        result.append(SGDG(stiefel, lr=5e-5, stiefel=True, retraction_interval=100))
    if euclidean:
        result.append(torch.optim.AdamW(euclidean, weight_decay=0))
    if getattr(model, "_moe_rotation_graphs", False):
        from twinquant.training.moe.rotation import install_batched_rotation

        install_batched_rotation(result, graphs=True)
    return result


def synchronize_sparse_rotations(params, bucket_elements=2 * 1024**2):
    """Every rank joins the same collectives, including unobserved experts."""
    replicas = [(n, p) for n, p in params if rotation_name(n)]
    if world_size() == 1 or not replicas:
        return
    active = torch.tensor([p.grad is not None for _, p in replicas],
                          dtype=torch.int32, device=replicas[0][1].device)
    dist.all_reduce(active, op=dist.ReduceOp.MAX)
    present = active.tolist()
    start = 0
    while start < len(replicas):
        end, count = start, 0
        while end < len(replicas) and (count == 0 or count + replicas[end][1].numel() <= bucket_elements):
            count += replicas[end][1].numel()
            end += 1
        flat = torch.cat([
            (p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1)
            for _, p in replicas[start:end]
        ])
        dist.all_reduce(flat)
        flat.div_(world_size())
        offset = 0
        for index in range(start, end):
            parameter = replicas[index][1]
            parameter.grad = flat[offset:offset + parameter.numel()].view_as(parameter) if present[index] else None
            offset += parameter.numel()
        start = end


def synchronize_and_clip(
    model, max_norm=1.0, accumulation_steps=1, *, mode="legacy", statistics=None
):
    if mode not in ("legacy", "tangent"):
        raise ValueError("Gradient clipping mode must be legacy or tangent")
    params = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    sparse = getattr(getattr(model, "config", None), "model_type", None) == "qwen3_moe"
    if sparse:
        synchronize_sparse_rotations(params)
    device = params[0][1].device
    squared = torch.zeros((), device=device)
    raw_squared = torch.zeros_like(squared)
    for name, parameter in params:
        grad = parameter.grad
        if grad is None:
            continue
        if accumulation_steps != 1:
            grad.div_(accumulation_steps)
        if world_size() > 1 and rotation_name(name) and not sparse:
            dist.all_reduce(grad)
            grad.div_(world_size())
        local = grad.to_local() if isinstance(grad, DTensor) else grad
        raw = local.float().square().sum()
        raw_squared += raw if isinstance(grad, DTensor) else raw / world_size()
        if mode == "tangent" and rotation_name(name) and name.endswith((".Q", ".weight")):
            # These orthogonal parameters are replicated, including under FSDP.
            if isinstance(grad, DTensor):
                raise ValueError("Orthogonal gradient projection requires an unsharded parameter")
            q = parameter.detach().float()
            gqt = local.float() @ q.T
            local.copy_(local.float() - 0.5 * (gqt + gqt.T) @ q)
        contribution = local.float().square().sum()
        squared += contribution if isinstance(grad, DTensor) else contribution / world_size()
    if world_size() > 1:
        dist.all_reduce(squared)
        dist.all_reduce(raw_squared)
    norm = squared.sqrt()
    if not torch.isfinite(norm) or not torch.isfinite(raw_squared):
        raise FloatingPointError("Non-finite global gradient norm")
    ratio = (max_norm / norm.clamp_min(1e-12)).clamp_max(1)
    for _, parameter in params:
        if parameter.grad is not None:
            grad = parameter.grad
            (grad.to_local() if isinstance(grad, DTensor) else grad).mul_(ratio)
    if statistics is not None:
        statistics.update(
            raw_gradient_norm=float(raw_squared.sqrt()),
            effective_gradient_norm=float(norm),
            clip_coefficient=float(ratio),
        )
    return float(norm)
