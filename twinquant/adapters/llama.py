from .base import ModelAdapter, build_rotary


class LlamaAdapter(ModelAdapter):
    family = "llama"

    def restore_buffers(self, model):
        from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding

        model.model.rotary_emb = build_rotary(LlamaRotaryEmbedding, model.config)
