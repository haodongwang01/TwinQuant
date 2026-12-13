"""Self-contained, versioned integer deployment files."""

import hashlib
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from twinquant.artifacts.io import atomic_json
from .manifest import FORMAT, read_manifest


def checksum(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            value.update(block)
    return value.hexdigest()


def _read(root, entry):
    name = entry["file"]
    if Path(name).name != name:
        raise ValueError("Deployment shards must be local files")
    path = root / name
    if path.stat().st_size != entry["size"] or checksum(path) != entry["sha256"]:
        raise ValueError(f"Deployment checksum mismatch: {name}")
    return load_file(str(path), device="cpu")


def load_inference(path, *, device="cpu", dtype=None):
    from transformers import AutoConfig
    from twinquant.inference.model import build_model, install_layer

    root = Path(path)
    manifest = read_manifest(root)
    expected = getattr(torch, manifest["dtype"])
    if dtype is not None and dtype != expected:
        raise ValueError("Deployment activation dtype cannot be changed")
    config = AutoConfig.from_pretrained(root, local_files_only=True)
    if config.model_type != manifest["model_family"] or config.num_hidden_layers != len(
        manifest["layers"]
    ):
        raise ValueError("Deployment architecture disagrees with its manifest")
    state = _read(root, manifest["root"])
    model = build_model(config, manifest, state)
    root_keys = {k: v for k, v in state.items() if not k.endswith("inv_freq")}
    result = model.load_state_dict(root_keys, strict=False, assign=True)
    if result.unexpected_keys or any(
        not k.startswith("model.layers.") for k in result.missing_keys
    ):
        raise ValueError(f"Invalid deployment root tensors: {result}")
    for layer, entry in zip(model.model.layers, manifest["layers"]):
        install_layer(layer, entry, _read(root, entry))
        layer.to(device)
    if any(t.is_meta for t in (*model.parameters(), *model.buffers())):
        raise ValueError("Deployment contains uninitialized tensors")
    model.to(device).eval().requires_grad_(False)
    if config.model_type in ('qwen3', 'llama'):
        from twinquant.inference.sibling_modules import install_shared_inputs

        install_shared_inputs(model)
    model.config.use_cache = False
    model.deployment_metadata = {
        "format": FORMAT,
        "manifest_sha256": checksum(root / "twinquant.json"),
        "model_family": manifest["model_family"],
        "dtype": manifest["dtype"],
    }
    if config.model_type == "qwen3_moe":
        from twinquant.inference.moe import install_grouped_experts

        install_grouped_experts(model)
    else:
        from twinquant.inference.normalization import install_exact_norms

        install_exact_norms(model)
    return model


def save_inference(model, tokenizer, path, *, decoder="hf"):
    """Write an already materialized integer model; training exports use this too."""
    from twinquant.inference.linear import NativeInt4Linear
    from twinquant.kernels.layout import LAYOUT_VERSIONS

    root = Path(path)
    root.mkdir(parents=True, exist_ok=True)
    if (root / "twinquant.json").exists():
        raise FileExistsError("Refusing to replace an existing deployment")
    model.config.save_pretrained(root)
    tokenizer.save_pretrained(root)
    dtype = model.model.embed_tokens.weight.dtype
    groups = {m.group_size for m in model.modules() if isinstance(m, NativeInt4Linear)}
    if len(groups) != 1:
        raise ValueError("Deployment projections must use one quantization group size")
    group_size = groups.pop()
    if group_size == 64 and model.config.model_type == "qwen3_moe":
        raise ValueError("GS64 currently supports dense Qwen/Llama models only")
    manifest = {
        "format": FORMAT,
        "layout_version": LAYOUT_VERSIONS[group_size],
        "decoder": decoder,
        "model_family": model.config.model_type,
        "dtype": str(dtype).split(".")[-1],
        "rotation_fp32": getattr(getattr(model, "R1", None), "compute_fp32", False),
        "layers": [],
    }

    def write(name, state):
        target = root / name
        save_file(
            {k: v.detach().cpu().contiguous().clone() for k, v in state.items()},
            str(target),
        )
        return {"file": name, "sha256": checksum(target), "size": target.stat().st_size}

    for i, layer in enumerate(model.model.layers):
        modules = {
            n: m.specification()
            for n, m in layer.named_modules()
            if isinstance(m, NativeInt4Linear)
        }
        if not modules:
            raise ValueError("Deployment layer has no integer projections")
        state = {
            k: v
            for k, v in layer.state_dict().items()
            if not k.startswith(
                ("smooth_attn.", "smooth_mlp.", "smooth_o.", "self_attn.R2.")
            )
        }
        state.update({k: v for k, v in layer.named_buffers() if k.endswith("inv_freq")})
        entry = write(f"layer_{i:03d}.safetensors", state)
        entry["modules"] = modules
        manifest["layers"].append(entry)
    state = {
        k: v for k, v in model.state_dict().items() if not k.startswith("model.layers.")
    }
    state.update(
        {
            k: v
            for k, v in model.named_buffers()
            if not k.startswith("model.layers.") and k.endswith("inv_freq")
        }
    )
    manifest["root"] = write("root.safetensors", state)
    atomic_json(root / "twinquant.json", manifest)
    return manifest


def estimate_nbytes(path):
    manifest = read_manifest(path)
    return sum(entry["size"] for entry in [manifest["root"], *manifest["layers"]])
