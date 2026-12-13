"""Convert trained projections to frozen integer deployment modules."""

import torch
from twinquant.inference.linear import NativeInt4Linear
from twinquant.training.quantization.operands import pack_projection


@torch.no_grad()
def export_native_linear(module):
    return NativeInt4Linear(**vars(pack_projection(module)))


@torch.no_grad()
def materialize_integer(model):
    """Replace trained projections in place after folding trainable transforms."""
    from twinquant.training.modeling.linear import iter_linears

    for layer in model.model.layers:
        if model.config.model_type == "qwen3_moe":
            layer.mlp.gate.fold()
        for name, module in list(iter_linears(layer)):
            parent, _, leaf = name.rpartition(".")
            owner = layer.get_submodule(parent) if parent else layer
            setattr(owner, leaf, export_native_linear(module))
    if model.config.model_type == "qwen3_moe":
        from twinquant.inference.moe import install_grouped_experts

        install_grouped_experts(model)
    return model
