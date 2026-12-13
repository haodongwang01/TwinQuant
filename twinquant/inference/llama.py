# Copyright 2022 EleutherAI and the HuggingFace Inc. team.
# Licensed under the Apache License, Version 2.0.
"""SDPA Llama decoder with the explicit FP16 deployment numerical contract."""

import torch
from torch import nn
from torch.nn import functional as F
from transformers.cache_utils import DynamicCache
from transformers.activations import ACT2FN
from transformers.modeling_attn_mask_utils import AttentionMaskConverter
from transformers.modeling_outputs import (
    BaseModelOutputWithPast,
    CausalLMOutputWithPast,
)
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
from transformers.models.llama.modeling_llama import LlamaPreTrainedModel


class LlamaRMSNorm(nn.Module):
    def __init__(self, width, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width), requires_grad=False)
        self.variance_epsilon = eps

    def forward(self, x):
        dtype = x.dtype
        value = x.float()
        value = value * torch.rsqrt(
            value.pow(2).mean(-1, keepdim=True) + self.variance_epsilon
        )
        return self.weight * value.to(dtype)


class LlamaRotaryEmbedding(nn.Module):
    def __init__(self, config):
        super().__init__()
        rope_type = (config.rope_scaling or {}).get("rope_type", "default")
        freq, self.attention_scaling = ROPE_INIT_FUNCTIONS[rope_type](
            config, device=None
        )
        self.register_buffer("inv_freq", freq, persistent=False)

    @torch.no_grad()
    def forward(self, x, position_ids):
        freq = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1)
        positions = position_ids[:, None, :].float()
        with torch.autocast(device_type=x.device.type, enabled=False):
            phase = (freq @ positions).transpose(1, 2)
            phase = torch.cat((phase, phase), dim=-1)
            cos, sin = phase.cos(), phase.sin()
        return (cos * self.attention_scaling).to(x.dtype), (
            sin * self.attention_scaling
        ).to(x.dtype)


def rotate_half(x):
    first, second = x.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


def repeat_kv(x, groups):
    if groups == 1:
        return x
    b, h, s, d = x.shape
    return x[:, :, None, :, :].expand(b, h, groups, s, d).reshape(b, h * groups, s, d)


class Attention(nn.Module):
    def __init__(self, config, layer_idx=0):
        super().__init__()
        self.layer_idx = layer_idx
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.heads, self.kv_heads = (
            config.num_attention_heads,
            config.num_key_value_heads,
        )
        h, d = config.hidden_size, self.head_dim
        self.q_proj = nn.Linear(h, self.heads * d, bias=config.attention_bias)
        self.k_proj = nn.Linear(h, self.kv_heads * d, bias=config.attention_bias)
        self.v_proj = nn.Linear(h, self.kv_heads * d, bias=config.attention_bias)
        self.o_proj = nn.Linear(self.heads * d, h, bias=config.attention_bias)
        self.rotary_emb = LlamaRotaryEmbedding(config)

    def forward(self, x, attention_mask=None, position_embeddings=None, past_key_values=None):
        mask = attention_mask
        b, s, _ = x.shape
        q = self.q_proj(x).view(b, s, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, s, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, s, self.kv_heads, self.head_dim).transpose(1, 2)
        cos, sin = (value.unsqueeze(1) for value in position_embeddings)
        q, k = q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin
        if past_key_values is not None:
            k, v = past_key_values.update(k, v, self.layer_idx)
        k, v = (
            repeat_kv(k, self.heads // self.kv_heads),
            repeat_kv(v, self.heads // self.kv_heads),
        )
        if mask is not None:
            mask = mask[:, :, :, : k.shape[-2]]
            if mask.dtype != torch.bool and mask.dtype != q.dtype:
                mask = mask.to(q.dtype)
            if q.is_cuda:
                q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, dropout_p=0.0, is_causal=mask is None and s > 1
        )
        return self.o_proj(y.transpose(1, 2).contiguous().view(b, s, -1))


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        h, m = config.hidden_size, config.intermediate_size
        self.gate_proj = nn.Linear(h, m, bias=config.mlp_bias)
        self.up_proj = nn.Linear(h, m, bias=config.mlp_bias)
        self.down_proj = nn.Linear(m, h, bias=config.mlp_bias)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class DecoderLayer(nn.Module):
    def __init__(self, config, layer_idx=0):
        super().__init__()
        self.self_attn = Attention(config, layer_idx)
        self.mlp = MLP(config)
        self.input_layernorm = LlamaRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = LlamaRMSNorm(
            config.hidden_size, config.rms_norm_eps
        )

    def forward(
        self, hidden_states, attention_mask=None, position_embeddings=None,
        past_key_values=None, **kwargs
    ):
        x = hidden_states + self.self_attn(
            self.input_layernorm(hidden_states),
            attention_mask=attention_mask,
            position_embeddings=position_embeddings,
            past_key_values=past_key_values,
        )
        return (x + self.mlp(self.post_attention_layernorm(x)),)


class Decoder(nn.Module):
    supports_implicit_causal_mask = True

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(
            config.vocab_size, config.hidden_size, config.pad_token_id
        )
        self.layers = nn.ModuleList(
            DecoderLayer(config, i) for i in range(config.num_hidden_layers)
        )
        self.norm = LlamaRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = LlamaRotaryEmbedding(config)

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        inputs_embeds=None,
        use_cache=False,
        past_key_values=None,
        cache_position=None,
        return_dict=True,
        **kwargs,
    ):
        if use_cache and past_key_values is None:
            past_key_values = DynamicCache(config=self.config)
        x = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        past_length = past_key_values.get_seq_length() if past_key_values is not None else 0
        positions = (
            torch.arange(x.shape[1], device=x.device) + past_length
            if cache_position is None
            else cache_position
        )
        position_ids = positions.unsqueeze(0) if position_ids is None else position_ids
        mask = None
        implicit = isinstance(attention_mask, dict) and attention_mask == {
            "full_attention": None
        }
        if past_key_values is not None:
            # An explicit mask is necessary for multi-token chunks with a prefix:
            # SDPA's is_causal aligns to the upper left, not to the new tokens.
            if isinstance(attention_mask, dict):
                # Like HF Qwen3, a prepared mapping bypasses mask construction.
                # Its caller must align chunked causality with the cached prefix.
                if set(attention_mask) != {"full_attention"}:
                    raise ValueError("Expected a full_attention mask mapping")
                mask = attention_mask["full_attention"]
            elif attention_mask is not None and attention_mask.ndim == 4:
                mask = attention_mask
            else:
                maximum = past_key_values.get_max_cache_shape()
                length = maximum if maximum > 0 else past_length + x.shape[1]
                keys = torch.arange(length, device=x.device)
                mask = keys[None, :] <= positions.reshape(-1, 1)
                mask = mask[None, None].expand(x.shape[0], 1, -1, -1)
                if attention_mask is not None:
                    if attention_mask.ndim != 2 or attention_mask.shape[-1] != length:
                        raise ValueError("Cached attention_mask must cover the complete KV length")
                    mask = mask & attention_mask[:, None, None, :].bool()
        elif not implicit and not AttentionMaskConverter._ignore_causal_mask_sdpa(
            attention_mask, inputs_embeds=x, past_key_values_length=0, is_training=False
        ):
            minimum = torch.finfo(x.dtype).min
            if attention_mask.ndim == 4:
                mask = attention_mask
            else:
                mask = torch.full(
                    (x.shape[1], attention_mask.shape[-1]),
                    minimum,
                    device=x.device,
                    dtype=x.dtype,
                )
                if x.shape[1] != 1:
                    mask = torch.triu(mask, diagonal=1)
                mask *= torch.arange(
                    mask.shape[-1], device=x.device
                ) > positions.reshape(-1, 1)
                mask = mask[None, None].expand(x.shape[0], 1, -1, -1).clone()
                length = attention_mask.shape[-1]
                padding = (
                    mask[:, :, :, :length]
                    + attention_mask[:, None, None, :].to(mask.device)
                ) == 0
                mask[:, :, :, :length] = mask[:, :, :, :length].masked_fill(
                    padding, minimum
                )
            if x.is_cuda:
                mask = AttentionMaskConverter._unmask_unattended(mask, minimum)
        embeddings = self.rotary_emb(x, position_ids)
        for layer in self.layers:
            x = layer(x, attention_mask=mask, position_embeddings=embeddings,
                      past_key_values=past_key_values)[0]
        x = self.norm(x)
        cache = past_key_values if use_cache else None
        if return_dict:
            return BaseModelOutputWithPast(last_hidden_state=x, past_key_values=cache)
        return (x, cache) if cache is not None else (x,)


class LlamaForCausalLM(LlamaPreTrainedModel):
    fp32_logits = True
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}
    _no_split_modules = ["DecoderLayer"]

    def __init__(self, config):
        super().__init__(config)
        if getattr(config, "pretraining_tp", 1) != 1:
            raise ValueError(
                "The FP16 SDPA deployment contract requires pretraining_tp=1"
            )
        self.model = Decoder(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def get_output_embeddings(self):
        return self.lm_head

    def forward(self, input_ids=None, num_logits_to_keep=0, **kwargs):
        output = self.model(input_ids=input_ids, **kwargs)
        return CausalLMOutputWithPast(
            logits=self.lm_head(output[0][:, -num_logits_to_keep:, :]).float(),
            past_key_values=output.past_key_values if hasattr(output, "past_key_values")
            else (output[1] if len(output) > 1 else None),
        )
