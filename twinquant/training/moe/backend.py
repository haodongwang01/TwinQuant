"""Execution-only MoE optimizations with canonical projection arithmetic."""

import torch

from twinquant.adapters.moe import Experts

VERSION = "qdq_execution_v3"


def route(indices, experts):
    """Group slot-major routes once, preserving torch.where order per expert."""
    flat = indices.T.reshape(-1)
    order = torch.argsort(flat, stable=True)
    counts = torch.zeros(experts, device=indices.device, dtype=torch.int64)
    counts.scatter_add_(0, flat, torch.ones_like(flat))
    tokens = order.remainder(indices.shape[0]) if indices.shape[0] else order
    slots = order.div(max(1, indices.shape[0]), rounding_mode="floor")
    return tokens, slots, counts.cpu().tolist()


class RoutedExperts(Experts):
    """Share routing bookkeeping; keep native GEMMs and autograd ordering."""

    def forward(self, inputs, indices, weights):
        tokens, slots, counts = route(indices, len(self))
        output = torch.zeros_like(inputs)
        offset = 0
        for expert_id, count in enumerate(counts):
            if count:
                rows = tokens[offset:offset + count]
                positions = slots[offset:offset + count]
                value = self[expert_id](inputs[rows]) * weights[rows, positions, None]
                output.index_add_(0, rows, value.to(output.dtype))
                offset += count
        return output


def install_routing(model):
    """The retained calibration path and isolated execution-pilot baseline."""
    if model.config.model_type != "qwen3_moe":
        raise ValueError("The optimized MoE backend requires qwen3_moe")
    for layer in model.model.layers:
        if not isinstance(layer.mlp.experts, RoutedExperts):
            original = layer.mlp.experts
            layer.mlp.experts = RoutedExperts(original).train(original.training)
        for expert in layer.mlp.experts:
            for role in ("gate_proj", "up_proj"):
                getattr(expert, role)._moe_local_graph = True
    return model


def install(model, *, calibration=False):
    """Install validated execution by weight coordinates; preserve the recipe."""
    install_routing(model)
    if calibration:
        return model
    from twinquant.training.modeling.cache import enable_fast_metadata
    from twinquant.training.moe.qdq_experts import install_grouped_qdq
    from twinquant.training.kernels.activation_qdq import install as install_activation

    enable_fast_metadata(model)
    install_grouped_qdq(model)
    install_activation(model)
    if getattr(model.config, "weight_coordinates", "native") == "effective":
        from twinquant.training.kernels.effective_preparation_graph import install as install_preparation
        from twinquant.training.kernels.frozen_lsq import install as install_lsq

        install_lsq(model)
        model._moe_batched_validation = True
    else:
        from twinquant.training.kernels.preparation_graph import install as install_preparation

        model._moe_rotation_graphs = True
    install_preparation(model)
    return model
