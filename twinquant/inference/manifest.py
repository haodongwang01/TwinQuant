"""Lightweight deployment schema checks, also used by CLI configuration."""

import json
from pathlib import Path

FORMAT = "twinquant_inference_v1"
from twinquant.kernels.layout import LAYOUT_VERSION, LAYOUT_VERSIONS


def read_manifest(path):
    file = Path(path) / "twinquant.json"
    if not file.is_file():
        raise ValueError(
            "Unsupported checkpoint: a standalone TwinQuant deployment is required"
        )
    value = json.loads(file.read_text())
    if value.get("format") != FORMAT or value.get("layout_version") not in LAYOUT_VERSIONS.values():
        raise ValueError("Unsupported integer deployment format or layout version")
    if value.get("dtype") not in ("float16", "bfloat16") or not value.get("layers"):
        raise ValueError("Invalid deployment dtype or decoder layers")
    if value.get("decoder") not in ("hf", "llama_sdpa"):
        raise ValueError("Unsupported deployment decoder")
    if value.get("model_family") not in ("qwen3", "llama", "qwen3_moe"):
        raise ValueError("Unsupported deployment model family")
    if value["decoder"] == "llama_sdpa" and value["model_family"] != "llama":
        raise ValueError("Deployment decoder and model family disagree")
    entries = [value.get("root"), *value["layers"]]
    names = set()
    for entry in entries:
        if (
            not isinstance(entry, dict)
            or not {"file", "size", "sha256"} <= entry.keys()
        ):
            raise ValueError("Incomplete deployment shard entry")
        name = entry["file"]
        if not isinstance(name, str) or Path(name).name != name or name in names:
            raise ValueError("Deployment shards must be distinct local files")
        names.add(name)
    if any(not layer.get("modules") for layer in value["layers"]):
        raise ValueError("Deployment layer has no integer projection specifications")
    group_size = next(g for g, version in LAYOUT_VERSIONS.items() if version == value["layout_version"])
    if group_size == 64 and value["model_family"] == "qwen3_moe":
        raise ValueError("GS64 currently supports dense Qwen/Llama models only")
    for layer in value["layers"]:
        for specification in layer["modules"].values():
            if specification.get("group_size", 32) != group_size:
                raise ValueError("Projection group size disagrees with deployment layout")
    return value
