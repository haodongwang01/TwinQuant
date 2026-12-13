"""Batched independent QAT updates; preserve the reference transform algebra."""

from collections import defaultdict
import math

import torch

from twinquant.training.modeling import iter_linears


def all_finite(values):
    """Batch the finite predicate without a sum that could overflow."""
    values = [value for value in values if value.numel()]
    return not values or bool(torch.isfinite(torch.stack(
        torch._foreach_norm(values, float("inf")))).all())


def checked_conditions(matrix):
    """Screen small FP64 matrices on CPU; retain CUDA at the rejection boundary."""
    if not matrix.is_cuda or matrix.shape[-1] > 64:
        return torch.linalg.cond(matrix)
    values = torch.linalg.cond(matrix.cpu())
    # CPU/GPU SVD roundoff must not choose the side of the existing limit.
    # This margin exceeds the observed FP64 discrepancy by over five orders.
    if not bool(torch.isfinite(values).all()) or bool(((values - 10).abs() <= 1e-8).any()):
        return torch.linalg.cond(matrix).cpu()
    return values


def gradient_norms(parameters):
    """Keep each norm's reduction unchanged, synchronize once per kind/device."""
    result = {}
    for kind, suffix in (("q", ".Q"), ("s", ".A"), ("alpha", ".log_alpha"), ("d", ".log_delta")):
        groups = defaultdict(list)
        for name, parameter in parameters.items():
            if name.endswith(suffix) and parameter.grad is not None:
                groups[parameter.device].append(parameter.grad.norm())
        result[kind] = max((float(torch.stack(values).max()) for values in groups.values()), default=0.0)
    return result


@torch.no_grad()
def validate(model):
    from twinquant.training.stages.qat.transforms import transform_parameters

    batched = getattr(model, "_moe_batched_validation", False)
    finite = defaultdict(list)
    for parameter in transform_parameters(model).values():
        finite[parameter.device].append(parameter if batched else torch.isfinite(parameter).all())
    if any(not (all_finite(values) if batched else bool(torch.stack(values).all()))
           for values in finite.values()):
        raise FloatingPointError("Nonfinite transform parameter")
    groups = defaultdict(list)
    for _, module in iter_linears(model):
        if any(p.requires_grad for p in module.R.parameters()):
            groups[(module.R.Q.device, module.rank)].append(module)
    condition, orthogonality = 0.0, 0.0
    for (device, rank), modules in groups.items():
        q = torch.stack([m.R.Q for m in modules]).double()
        # Keep S()'s FP32 GEMM shape; the reference multiplies Q and S in FP64.
        s = torch.stack([m.R.S() for m in modules]).double()
        r = q @ s
        error = (q.transpose(-1, -2) @ q - torch.eye(rank, device=device)).flatten(1).norm(dim=1) / math.sqrt(rank)
        cond = checked_conditions(r) if batched else torch.linalg.cond(r)
        summary = ((float(cond.max()), float(error.max())) if batched else
                   torch.stack((cond.max(), error.max())).cpu().tolist())
        condition, orthogonality = max(condition, summary[0]), max(orthogonality, summary[1])
    if not math.isfinite(condition) or condition > 10 or not math.isfinite(orthogonality) or orthogonality > 1e-5:
        raise FloatingPointError(f"Invalid batched transform: condition={condition}, Q error={orthogonality}")
    return {"maximum_condition": condition, "maximum_q_orthogonality_error": orthogonality}


@torch.no_grad()
def update(model, parameters, optimizer, step, config):
    batched = getattr(model, "_moe_batched_validation", False)
    checks, groups = defaultdict(list), defaultdict(list)
    for name, parameter in parameters.items():
        if parameter.grad is None:
            if ".mlp.experts." not in name:
                raise FloatingPointError("Missing transform gradient: " + name)
            continue
        checks[parameter.device].append(parameter.grad if batched else torch.isfinite(parameter.grad).all())
        if name.endswith(".Q"):
            groups[(parameter.device, tuple(parameter.shape))].append(parameter)
    if any(not (all_finite(values) if batched else bool(torch.stack(values).all()))
           for values in checks.values()):
        raise FloatingPointError("Nonfinite transform gradient")
    eta = config.q_end + 0.5 * (config.q_start - config.q_end) * (
        1 + math.cos(math.pi * (step - 1) / max(1, config.steps - 1)))
    movement = []
    for (device, shape), params in groups.items():
        q = torch.stack(params).double()
        gradient = torch.stack([p.grad for p in params]).double()
        tangent = 0.5 * (q.transpose(-1, -2) @ gradient - gradient.transpose(-1, -2) @ q)
        norm = tangent.flatten(1).norm(dim=1)
        if not bool(torch.isfinite(norm).all()):
            raise FloatingPointError("Nonfinite Q tangent gradient")
        tangent = torch.where((norm > 1e-12)[:, None, None],
                              tangent / (norm.clamp_min(1e-12) / math.sqrt(shape[0]))[:, None, None], 0)
        eye = torch.eye(shape[0], device=device, dtype=torch.float64)
        result = (q @ torch.linalg.solve(eye + 0.5 * eta * tangent,
                                         eye - 0.5 * eta * tangent)).to(params[0].dtype)
        movement.append(((result - q.to(result.dtype)).flatten(1).norm(dim=1)
                         / q.to(result.dtype).flatten(1).norm(dim=1).clamp_min(1e-12)).max())
        torch._foreach_copy_(params, list(result.unbind()))
    optimizer.step()
    for name, parameter in parameters.items():
        if name.endswith(".log_delta"):
            parameter.clamp_(-math.log(4), math.log(4))
    report = validate(model)
    report["maximum_q_relative_step"] = max((float(v) for v in movement), default=0.0)
    return report
