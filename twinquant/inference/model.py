"""Build deployment topology directly from its explicit numerical contract."""

import torch
from torch import nn

from twinquant.inference.linear import NativeInt4Linear


class FrozenRotation(nn.Module):
    def __init__(self, size, compute_fp32):
        super().__init__()
        self.register_buffer("weight", torch.empty(size, size))
        self.compute_fp32 = compute_fp32

    def forward(self, value, transpose=False):
        weight = self.weight.to(value.device)
        if transpose:
            weight = weight.T
        if self.compute_fp32:
            return (value.float() @ weight.float()).to(value.dtype)
        return value @ weight


def attach_rotation(model, rotation):
    model.R1 = rotation

    def inputs(module, args, kwargs):
        ids = kwargs.get("input_ids", args[0] if args else None)
        value = kwargs.get("inputs_embeds")
        if ids is not None and value is not None:
            return args, kwargs
        if value is None and ids is not None:
            value = module.embed_tokens(ids)
        if value is not None:
            kwargs = dict(kwargs, inputs_embeds=rotation(value))
            if args:
                args = (None, *args[1:])
            else:
                kwargs["input_ids"] = None
        return args, kwargs

    def head(_module, args):
        return (rotation(args[0], transpose=True), *args[1:])

    model.model.register_forward_pre_hook(inputs, with_kwargs=True)
    model.lm_head.register_forward_pre_hook(head)


def replace(root, name, module):
    parent, _, leaf = name.rpartition(".")
    setattr(root.get_submodule(parent) if parent else root, leaf, module)


def restore_buffers(module, state):
    """Restore saved RoPE frequencies, including nonpersistent FP16 rounding."""
    for name, value in state.items():
        if not name.endswith("inv_freq"):
            continue
        parent, _, leaf = name.rpartition(".")
        owner = module.get_submodule(parent)
        owner.register_buffer(leaf, value, persistent=False)
        if hasattr(owner, "original_inv_freq"):
            owner.original_inv_freq = value


def build_model(config, manifest, root_state):
    from transformers import AutoModelForCausalLM

    config._attn_implementation = "sdpa"
    with torch.device("meta"):
        if manifest["decoder"] == "llama_sdpa":
            from .llama import LlamaForCausalLM

            model = LlamaForCausalLM(config)
        elif manifest["decoder"] == "hf":
            model = AutoModelForCausalLM.from_config(
                config, dtype=getattr(torch, manifest["dtype"])
            )
        else:
            raise ValueError("Unsupported deployment decoder")
        if config.model_type == "qwen3_moe":
            from twinquant.adapters.moe import install_topology

            install_topology(model)
            for layer in model.model.layers:
                layer.mlp.gate.weight_coordinates = "effective"
        if "R1.weight" in root_state:
            attach_rotation(
                model,
                FrozenRotation(
                    root_state["R1.weight"].shape[0], manifest["rotation_fp32"]
                ),
            )
    restore_buffers(model, root_state)
    return model


def install_layer(layer, entry, state):
    for name, spec in entry["modules"].items():
        replace(
            layer, name, NativeInt4Linear.from_state(spec, state, prefix=name + ".")
        )
    restore_buffers(layer, state)
    tensors = {k: v for k, v in state.items() if not k.endswith("inv_freq")}
    layer.load_state_dict(tensors, strict=True, assign=True)
