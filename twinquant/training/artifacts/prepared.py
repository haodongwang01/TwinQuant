"""Native-model prepared weights and quantization state."""

from __future__ import annotations
from pathlib import Path
import torch
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM
from twinquant.training.modeling import adapt_model, iter_linears
from twinquant.artifacts.io import atomic_save, load
from twinquant.training.quantization.scales import LearnedPackedScaleMaster


def save_prepared(model, root):
    if any(
        getattr(m, "_qat_transform", None) is not None for _, m in iter_linears(model)
    ):
        raise ValueError(
            "Materialize live QAT transforms before exporting a prepared model"
        )
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    # Prepared payloads may be hardlinked into an initialization trial.
    # Hugging Face save_pretrained writes config.json in place; replace it
    # atomically just like the tensor files so the original inode stays intact.
    temporary_config = root / "config.json.tmp"
    model.config.to_json_file(temporary_config, use_diff=True)
    temporary_config.replace(root / "config.json")
    for i, layer in enumerate(model.model.layers):
        atomic_save(root / f"layer_{i:03d}.pt", layer.state_dict())
    atomic_save(
        root / "root.pt",
        {
            k: v
            for k, v in model.state_dict().items()
            if not k.startswith("model.layers.")
        },
    )


def load_prepared(root, down_bits, *, group_size=None):
    root = Path(root)
    hf_config = AutoConfig.from_pretrained(root, local_files_only=True)
    if group_size is not None and getattr(hf_config, "twinquant_group_size", 32) != group_size:
        raise ValueError("Prepared group size disagrees with the training identity")
    hf_config._attn_implementation = "sdpa"
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(hf_config, dtype=torch.bfloat16)
        adapt_model(model, down_bits=down_bits, initialize=False)
    for index, layer in enumerate(model.model.layers):
        state = load(root / f"layer_{index:03d}.pt", mmap=True)
        for name, module in iter_linears(layer):
            prefix = name + "._v12_weight_scale_masters."
            if module.packed_weight_bits == 16:
                continue
            shapes = {
                "l1r": (module.out_features, module.rank),
                "rtl2": (module.rank, module.in_features),
                "e": (module.out_features, module.in_features),
            }
            module._v12_weight_scale_masters = nn.ModuleDict(
                {
                    part: LearnedPackedScaleMaster.from_state(
                        {
                            key: state[prefix + part + "." + key]
                            for key in ("qweight", "initial_scale", "log_scale")
                        },
                        shape=shape,
                        bits=module.packed_weight_bits,
                        group_size=min(shape[1], module.packed_residual_group_size if part == "e" else module.packed_lowrank_group_size),
                    )
                    for part, shape in shapes.items()
                }
            )
        layer.load_state_dict(state, strict=True, assign=True)
    model.load_state_dict(load(root / "root.pt", mmap=True), strict=False, assign=True)
    # Rotary frequencies are nonpersistent buffers; materialize them explicitly.
    from twinquant.adapters import resolve_adapter

    resolve_adapter(hf_config).restore_buffers(model)
    if any(p.is_meta for p in model.parameters()):
        raise RuntimeError("Prepared model contains unmaterialized parameters")
    for name, parameter in model.named_parameters():
        if getattr(hf_config, "preserve_qat_factor_layout", False) and name.endswith(
            (".L1", ".L2")
        ):
            continue
        if not parameter.is_contiguous():
            parameter.data = parameter.data.contiguous()
    return model
