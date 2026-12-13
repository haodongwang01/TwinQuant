"""Architecture contract; importing adapters never imports PyTorch."""

from dataclasses import dataclass

PROJECTIONS = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)


@dataclass(frozen=True)
class ModelLayout:
    depth: int
    hidden: int
    intermediate: int
    heads: int
    kv_heads: int
    head_dim: int
    tied: bool

    @classmethod
    def from_config(cls, config):
        from . import get_adapter

        return get_adapter(config.model_type).layout(config)

    @property
    def anchors(self):
        return tuple(sorted({i * (self.depth - 1) // 4 for i in range(5)}))

    def shapes(self):
        q, kv = self.heads * self.head_dim, self.kv_heads * self.head_dim
        h, m = self.hidden, self.intermediate
        return dict(zip(PROJECTIONS, ((q, h), (kv, h), (kv, h), (h, q), (m, h), (m, h), (h, m))))


def build_rotary(cls, config):
    try:
        return cls(config, device="cpu")
    except TypeError:
        import torch

        with torch.device("cpu"):
            return cls(config)


class ModelAdapter:
    family = ""

    def prepare_topology(self, model):
        """Materialize model-specific projection owners before adaptation."""


    def layout(self, config):
        if config.model_type != self.family:
            raise ValueError(f"{self.family} adapter cannot load {config.model_type}")
        required = (
            "num_hidden_layers",
            "hidden_size",
            "intermediate_size",
            "num_attention_heads",
            "num_key_value_heads",
            "tie_word_embeddings",
        )
        if any(not hasattr(config, name) for name in required):
            raise ValueError(f"Incomplete {self.family} architecture configuration")
        if min(getattr(config, name) for name in required[:-1]) < 1:
            raise ValueError("Model dimensions must be positive")
        value = ModelLayout(
            config.num_hidden_layers,
            config.hidden_size,
            config.intermediate_size,
            config.num_attention_heads,
            config.num_key_value_heads,
            getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads,
            config.tie_word_embeddings,
        )
        if (
            min(
                value.depth,
                value.hidden,
                value.intermediate,
                value.heads,
                value.kv_heads,
                value.head_dim,
            )
            < 1
            or value.heads % value.kv_heads
        ):
            raise ValueError("Invalid model dimensions or grouped-query attention layout")
        return value

    def validate_attention(self, config):
        kinds = getattr(config, "layer_types", None)
        if kinds is not None and any(kind != "full_attention" for kind in kinds):
            raise ValueError("The shared pipeline currently requires full-attention decoder layers")

    def layers(self, model):
        return model.model.layers

    def projections(self, layer):
        return {role: layer.get_submodule(role) for role in PROJECTIONS}

    def norm_sites(self, model):
        sites = [(model.model.norm, [model.lm_head])]
        for layer in self.layers(model):
            p = self.projections(layer)
            sites.extend(
                (
                    (
                        layer.input_layernorm,
                        [p["self_attn." + role] for role in ("q_proj", "k_proj", "v_proj")],
                    ),
                    (layer.post_attention_layernorm, [p["mlp.gate_proj"], p["mlp.up_proj"]]),
                )
            )
        return sites

    def load_native(self, path):
        import torch
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(
            path, dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa"
        )
        self.layout(model.config)
        self.validate_attention(model.config)
        return model.eval().requires_grad_(False)


    def restore_buffers(self, model):
        raise NotImplementedError(
            "Adapters must restore nonpersistent model buffers after meta loading"
        )
