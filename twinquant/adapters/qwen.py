from .base import ModelAdapter, build_rotary


class QwenAdapter(ModelAdapter):
    family = "qwen3"

    def restore_buffers(self, model):
        from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding

        model.model.rotary_emb = build_rotary(Qwen3RotaryEmbedding, model.config)
