"""Qwen3 routed experts; dense model contracts remain independent."""

from dataclasses import asdict, dataclass

from .base import ModelAdapter, ModelLayout, PROJECTIONS, build_rotary


@dataclass(frozen=True)
class MoeLayout(ModelLayout):
    experts: int
    top_k: int

    def shapes(self):
        result = {k: v for k, v in super().shapes().items() if k.startswith("self_attn.")}
        for expert in range(self.experts):
            for role in ("gate_proj", "up_proj", "down_proj"):
                shape = (self.hidden, self.intermediate) if role == "down_proj" else (self.intermediate, self.hidden)
                result[f"mlp.experts.{expert}.{role}"] = shape
        return result


class QwenMoeAdapter(ModelAdapter):
    family = "qwen3_moe"

    def layout(self, config):
        base = super().layout(config)
        if config.decoder_sparse_step != 1 or config.mlp_only_layers:
            raise ValueError("The Qwen3 MoE adapter requires routed experts in every decoder layer")
        if config.hidden_act != "silu":
            raise ValueError("Qwen3 MoE requires SiLU experts")
        experts = getattr(config, "num_experts", getattr(config, "num_local_experts", 0))
        if not 1 <= config.num_experts_per_tok <= experts or config.moe_intermediate_size < 1:
            raise ValueError("Invalid MoE expert dimensions or top-k")
        return MoeLayout(**{**asdict(base), "intermediate": config.moe_intermediate_size},
                         experts=experts, top_k=config.num_experts_per_tok)

    def prepare_topology(self, model):
        from .moe import install_topology

        install_topology(model)

    def projections(self, layer):
        result = {name: layer.get_submodule(name) for name in PROJECTIONS[:4]}
        for index, expert in enumerate(layer.mlp.experts):
            for role in ("gate_proj", "up_proj", "down_proj"):
                result[f"mlp.experts.{index}.{role}"] = getattr(expert, role)
        return result

    def norm_sites(self, model):
        sites = [(model.model.norm, [model.lm_head])]
        for layer in self.layers(model):
            sites.append((layer.input_layernorm, [getattr(layer.self_attn, role) for role in ("q_proj", "k_proj", "v_proj")]))
            inputs = [layer.mlp.gate]
            for expert in layer.mlp.experts:
                inputs.extend((expert.gate_proj, expert.up_proj))
            sites.append((layer.post_attention_layernorm, inputs))
        return sites


    def validate_attention(self, config):
        super().validate_attention(config)
        if config.sliding_window is not None:
            raise ValueError("Qwen3 MoE currently requires full causal attention")

    def restore_buffers(self, model):
        from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeRotaryEmbedding

        model.model.rotary_emb = build_rotary(Qwen3MoeRotaryEmbedding, model.config)
