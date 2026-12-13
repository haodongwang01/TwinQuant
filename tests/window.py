"""Independent real-layer replicas for numerical and timing tests."""

import copy
import weakref

import torch
from torch import nn

from twinquant.training.modeling import iter_linears


class Window(nn.Module):
    def __init__(self, config, layers, rotation):
        super().__init__()
        self.config = copy.copy(config)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList(layers)
        self.R1 = rotation

    def forward(self, prefix):
        hidden = prefix["hidden"]
        for layer in self.model.layers:
            hidden = layer(hidden, **prefix["kwargs"])
            if isinstance(hidden, tuple):
                hidden = hidden[0]
        return hidden


def replica(model, start, end, device):
    """Deep copies require explicit rebinding of unregistered weak owners/state."""
    originals = list(model.model.layers[start:end])
    for layer in originals:
        if hasattr(layer.mlp.experts, "clear"):
            layer.mlp.experts.clear()
        for _, module in iter_linears(layer):
            module._clear_training_cache()
    layers = copy.deepcopy(originals)
    rotation = copy.deepcopy(model.R1).to(device)
    for original, layer in zip(originals, layers):
        layer._forward_pre_hooks.clear()  # Remove the source model's device-placement hook.
        owners = {id(m): layer.get_submodule(name) for name, m in original.named_modules()}
        owners[id(model.R1)] = rotation
        for name, old in iter_linears(original):
            new = layer.get_submodule(name)
            for attribute in ("_r1_ref", "_r2_ref", "_smooth_ref"):
                ref = getattr(old, attribute)
                object.__setattr__(new, attribute, weakref.ref(owners[id(ref())]) if ref else None)
            if getattr(old, "_qat_transform", None) is not None:
                for key, value in vars(old._qat_transform).items():
                    setattr(new._qat_transform, key, value.detach().to(device).clone()
                            if isinstance(value, torch.Tensor) else value)
        if hasattr(layer.mlp.gate, "bind"):
            layer.mlp.gate.bind(rotation, original.mlp.gate.weight_coordinates)
        layer.to(device)
    return Window(model.config, layers, rotation).train()
