"""Read existing TwinQuant artifacts without rewriting or requantizing them."""
from hashlib import sha256
import json
from pathlib import Path


def digest(path):
    result = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


class Checkpoint:
    def __init__(self, path, *, manifest_sha256=None, config_sha256=None):
        from twinquant.inference.manifest import read_manifest
        from .compat import ARCHITECTURES
        self.path = Path(path).resolve(strict=True)
        self.manifest_hash = digest(self.path / "twinquant.json")
        self.config_hash = digest(self.path / "config.json")
        if manifest_sha256 and manifest_sha256 != self.manifest_hash:
            raise ValueError("Checkpoint manifest changed since worker configuration")
        if config_sha256 and config_sha256 != self.config_hash:
            raise ValueError("Checkpoint config changed since worker configuration")
        self.manifest = read_manifest(self.path)
        self.config = json.loads((self.path / "config.json").read_text())
        m, c = self.manifest, self.config
        if m["model_family"] not in ARCHITECTURES or c["model_type"] != m["model_family"]:
            raise ValueError("Only dense TwinQuant Qwen3/Llama checkpoints are supported")
        if c["num_hidden_layers"] != len(m["layers"]):
            raise ValueError("Config layer count disagrees with manifest")
        if c.get("hidden_act") != "silu" or c.get("pretraining_tp", 1) != 1:
            raise ValueError("Only SiLU and pretraining_tp=1 are supported")
        if c.get("use_sliding_window") or c.get("sliding_window") or any(
            t != "full_attention" for t in c.get("layer_types", [])
        ):
            raise ValueError("Sliding or hybrid attention is not supported")
        rope = c.get("rope_parameters") or c.get("rope_scaling") or {}
        if rope.get("rope_type", rope.get("type", "default")) not in ("default", "llama3"):
            raise ValueError("Only static default/llama3 saved RoPE is supported")
        self.head_dim = c.get("head_dim", c["hidden_size"] // c["num_attention_heads"])
        if (m["decoder"] == "llama_sdpa"
                and self.head_dim != c["hidden_size"] // c["num_attention_heads"]):
            raise ValueError("Saved Llama decoder head geometry disagrees with config")
        if self.head_dim % 2 or c["num_attention_heads"] % c["num_key_value_heads"]:
            raise ValueError("Invalid attention head geometry")
        h, d, heads, kv, mid = (c["hidden_size"], self.head_dim,
                               c["num_attention_heads"], c["num_key_value_heads"], c["intermediate_size"])
        self.shapes = {
            "self_attn.q_proj": (h, heads * d), "self_attn.k_proj": (h, kv * d),
            "self_attn.v_proj": (h, kv * d), "self_attn.o_proj": (heads * d, h),
            "mlp.gate_proj": (h, mid), "mlp.up_proj": (h, mid), "mlp.down_proj": (mid, h),
        }
        for entry in (m["root"], *m["layers"]):
            p = self.path / entry["file"]
            if p.resolve().parent != self.path:
                raise ValueError("Checkpoint shard escapes its directory")
            if type(entry["size"]) is not int or entry["size"] <= 0:
                raise ValueError("Invalid shard size")
            if not isinstance(entry["sha256"], str) or len(entry["sha256"]) != 64:
                raise ValueError("Invalid shard SHA256")
        for layer in m["layers"]:
            for name, spec in layer["modules"].items():
                if name not in self.shapes:
                    raise ValueError(f"Unsupported integer module: {name}")
                if (spec.get("in_features"), spec.get("out_features")) != self.shapes[name]:
                    raise ValueError(f"Projection dimensions disagree with config: {name}")
                if any(type(spec.get(k)) is not int for k in ("in_features", "out_features", "rank", "bits")):
                    raise ValueError("Projection dimensions, rank and bits must be integers")
                if spec["rank"] <= 0 or spec["rank"] % spec.get("group_size", 32) or spec["bits"] not in (4, 8):
                    raise ValueError("Invalid projection rank or bit width")
                if spec.get("numerical_mode") not in ("qwen", "packed"):
                    raise ValueError("Invalid projection numerical mode")

    @property
    def architecture(self):
        from .compat import ARCHITECTURES
        return ARCHITECTURES[self.manifest["model_family"]]

    def read(self, entry):
        from safetensors.torch import load_file
        file = self.path / entry["file"]
        if file.stat().st_size != entry["size"] or digest(file) != entry["sha256"]:
            raise ValueError(f"Checkpoint size/SHA256 mismatch: {entry['file']}")
        return load_file(str(file), device="cpu")

    def audit(self):
        """Validate every shard's hash and tensors without constructing a GPU model."""
        from torch import nn
        from .model import PackedDecoder, PackedLayer
        factory = lambda **kwargs: nn.Identity()
        root = PackedDecoder(self, device="cpu", attention_factory=factory, load_layers=False)
        del root
        for index, entry in enumerate(self.manifest["layers"]):
            layer = PackedLayer(self, self.read(entry), "cpu", index, factory)
            del layer
        return {
            "manifest_sha256": self.manifest_hash, "config_sha256": self.config_hash,
            "architecture": self.architecture, "layers": len(self.manifest["layers"]),
            "dtype": self.manifest["dtype"],
            "integer_modules": sum(len(x["modules"]) for x in self.manifest["layers"]),
        }
