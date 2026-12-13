"""Shared MoE topology with no dependency on training or inference backends."""

import weakref

import torch
from torch import nn
from torch.nn import functional as F


class Expert(nn.Module):
    def __init__(self, gate, up, down):
        super().__init__()
        for name, weight in (("gate_proj", gate), ("up_proj", up), ("down_proj", down)):
            linear = nn.Linear(weight.shape[1], weight.shape[0], bias=False, device="meta", dtype=weight.dtype)
            linear.weight = nn.Parameter(weight.detach(), requires_grad=False)
            setattr(self, name, linear)

    def forward(self, inputs):
        return self.down_proj(F.silu(self.gate_proj(inputs)) * self.up_proj(inputs))


class Experts(nn.ModuleList):
    def forward(self, inputs, indices, weights):
        output = torch.zeros_like(inputs)
        for expert_id in indices.unique(sorted=True).tolist():
            slots, tokens = torch.where(indices.T == expert_id)
            value = self[expert_id](inputs[tokens]) * weights[tokens, slots, None]
            output.index_add_(0, tokens, value.to(output.dtype))
        return output


class Router(nn.Module):
    sequence_local_floating = True

    def __init__(self, original):
        super().__init__()
        self.weight = nn.Parameter(original.weight.detach(), requires_grad=False)
        self.top_k = original.top_k
        self.norm_topk_prob = original.norm_topk_prob
        self.hidden_dim = original.hidden_dim
        self.weight_coordinates = "native"
        object.__setattr__(self, "_rotation_ref", None)

    def bind(self, rotation, coordinates):
        object.__setattr__(self, "_rotation_ref", weakref.ref(rotation))
        self.weight_coordinates = coordinates

    def effective_weight(self):
        if self._rotation_ref is None or self.weight_coordinates == "effective":
            return self.weight
        rotation = self._rotation_ref().weight
        return (self.weight.float() @ rotation.float()).to(self.weight.dtype)

    @torch.no_grad()
    def fold(self):
        if self.weight_coordinates == "native":
            self.weight.copy_(self.effective_weight())
            self.weight_coordinates = "effective"

    def logits(self, inputs):
        return F.linear(inputs, self.effective_weight())

    def forward(self, inputs):
        logits = self.logits(inputs).reshape(-1, self.weight.shape[0])
        probabilities = F.softmax(logits, dim=-1, dtype=torch.float32)
        weights, indices = torch.topk(probabilities, self.top_k, dim=-1)
        if self.norm_topk_prob:
            weights = weights / weights.sum(-1, keepdim=True)
        return logits, weights.to(logits.dtype), indices


class SparseMoe(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.gate = Router(original.gate)
        packed = original.experts
        self.experts = Experts([
            Expert(*packed.gate_up_proj[index].chunk(2, dim=0), packed.down_proj[index])
            for index in range(packed.num_experts)
        ])

    def forward(self, hidden_states):
        _, weights, indices = self.gate(hidden_states)
        output = self.experts(hidden_states.reshape(-1, hidden_states.shape[-1]), indices, weights)
        return output.reshape_as(hidden_states)


def install_topology(model):
    for layer in model.model.layers:
        if not isinstance(layer.mlp, SparseMoe):
            layer.mlp = SparseMoe(layer.mlp)
