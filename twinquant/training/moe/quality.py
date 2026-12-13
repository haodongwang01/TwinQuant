"""Checkpoint-safe auxiliary losses (margin, router KL, MoE output)."""
import torch
from torch.nn import functional as F

QUALITY_DEFAULTS = {"router_weight": 0.0, "moe_output_weight": 0.0,
                    "margin_weight": 0.0, "quality_guard": False}


def token_positions(block, count=128):
    labels = torch.tensor(block.get("labels", block["input_ids"]))
    positions = torch.where(labels[1:] != -100)[0]
    if not len(positions):
        raise ValueError("Auxiliary targets require predicting tokens")
    indices = torch.linspace(0, len(positions) - 1, min(count, len(positions))).round().long()
    return positions[indices]


def margin_loss(logits, labels, teacher):
    """Match teacher top-1 versus next-seven gaps without benchmark labels."""
    if not isinstance(teacher, torch.Tensor) or teacher.shape != logits.shape:
        raise ValueError("Margin targets must be full teacher logits")
    mask = labels[:, 1:] != -100
    values, indices = teacher.detach()[:, :-1].topk(min(8, teacher.shape[-1]), dim=-1)
    student = logits[:, :-1].gather(-1, indices).float()
    values = values.float()
    reference = values[..., :1] - values[..., 1:]
    predicted = student[..., :1] - student[..., 1:]
    return F.smooth_l1_loss(predicted[mask], reference[mask])


def router_loss(student, teacher):
    p = F.log_softmax(teacher.float(), dim=-1)
    q = F.log_softmax(student.float(), dim=-1)
    return (p.exp() * (p - q)).sum(-1).mean()


def output_loss(student, teacher):
    return (student.float() - teacher.float()).square().mean() / teacher.float().square().mean().clamp_min(1e-12)


class _CheckpointOutputs(torch.autograd.Function):
    """Join hidden and auxiliary gradients before checkpoint recomputation.

    An auxiliary branch can become ready before the suffix hidden gradient.
    Joining all outputs prevents that branch from independently triggering this
    checkpoint. This identity preserves external loss/accumulation scaling.
    """

    @staticmethod
    def forward(ctx, hidden, router, reconstruction):
        ctx.set_materialize_grads(False)
        return hidden, router, reconstruction

    @staticmethod
    def backward(ctx, *gradients):
        return gradients


def checkpoint_outputs(values):
    return _CheckpointOutputs.apply(*values)


def layer_forward(layer, hidden, kwargs, target, config):
    """Local captures are recreated inside each checkpoint recomputation.

    Losses are explicit tensor outputs. Hooks never accumulate across forwards.
    Teacher outputs have already been mapped to the saved global R1 coordinates.
    """
    captured = {}
    positions = target["positions"]

    def router_hook(module, args, result):
        logits = result[0] if isinstance(result, tuple) else result
        captured["router"] = logits.reshape(-1, logits.shape[-1])[positions.to(logits.device)]

    def moe_hook(module, args, result):
        value = result[0] if isinstance(result, tuple) else result
        captured["output"] = value.reshape(-1, value.shape[-1])[positions.to(value.device)]

    handles = []
    if config.router_weight:
        handles.append(layer.mlp.gate.register_forward_hook(router_hook))
    if config.moe_output_weight:
        handles.append(layer.mlp.register_forward_hook(moe_hook))
    try:
        result = layer(hidden, **kwargs)
        value = result[0] if isinstance(result, tuple) else result
        zero = value.new_zeros((), dtype=torch.float32)
        route = router_loss(captured["router"], target["router"].to(value.device)) if config.router_weight else zero
        reconstruction = output_loss(captured["output"], target["output"].to(value.device)) if config.moe_output_weight else zero
        return value, route, reconstruction
    finally:
        for handle in handles:
            handle.remove()
