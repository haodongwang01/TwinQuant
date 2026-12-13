"""Shared synthetic SGLang test checkpoints, models and projections."""
from types import SimpleNamespace as NS

import torch
from transformers import LlamaConfig, Qwen3Config, Qwen3ForCausalLM

from twinquant.inference.llama import LlamaForCausalLM
from twinquant.integrations.sglang.projection import StageAIntegerLinear
from twinquant.kernels.runtime import pack_codes


def model_for(family):
    torch.manual_seed(409)
    config_cls, model_cls = (
        (LlamaConfig, LlamaForCausalLM) if family == "llama" else (Qwen3Config, Qwen3ForCausalLM)
    )
    config = config_cls(
        vocab_size=97,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=256,
        eos_token_id=None,
        pad_token_id=0,
    )
    config._attn_implementation = "sdpa"
    config.use_cache = False
    if family == "llama":
        config.rope_scaling = dict(
            rope_type="llama3",
            factor=8.0,
            low_freq_factor=1.0,
            high_freq_factor=4.0,
            original_max_position_embeddings=8192,
        )
        config.rope_parameters = {**config.rope_scaling, "rope_theta": 500000.0}
    return model_cls(config).eval().requires_grad_(False)


def projection(group, bits, dtype, device):
    """Build a synthetic StageAIntegerLinear module for unit and GPU tests."""
    parts = {}
    for name, (n, k) in {"rtl2": (64, 129), "l1r": (65, 64), "e": (65, 129)}.items():
        codes = torch.randint(-3, 4, (n, k), dtype=torch.int8, device=device)
        parts[name] = (
            pack_codes(codes, bits, group_size=group),
            torch.full((n, (k + group - 1) // group), 0.02, dtype=torch.float16, device=device),
        )
    return StageAIntegerLinear(
        129,
        65,
        64,
        bits=bits,
        group_size=group,
        numerical_mode="qwen" if dtype == torch.bfloat16 else "packed",
        parts=parts,
        smoothing=torch.linspace(0.8, 1.2, 129, device=device),
    )


def checkpoint(*, rotation=True, tied=False, coordinates="effective"):
    """Build an in-memory synthetic checkpoint descriptor with optional R1 rotation."""
    torch.manual_seed(483)
    matrix = torch.linalg.qr(torch.randn(8, 8)).Q.contiguous()
    tensors = {
        "model.embed_tokens.weight": torch.randn(1027, 8).bfloat16(),
        "lm_head.weight": torch.randn(1027, 8).bfloat16(),
        "model.norm.weight": torch.ones(8, dtype=torch.bfloat16),
        "model.rotary_emb.inv_freq": torch.tensor([1.0, 0.1, 0.01, 0.001]),
    }
    if rotation:
        tensors["R1.weight"] = matrix
    return NS(
        config=dict(
            vocab_size=1027,
            hidden_size=8,
            rms_norm_eps=1e-6,
            model_type="qwen3",
            tie_word_embeddings=tied,
            weight_coordinates=coordinates,
        ),
        manifest=dict(dtype="bfloat16", root={}, layers=[], rotation_fp32=True),
        head_dim=8,
        read=lambda _: {k: v.clone() for k, v in tensors.items()},
    )
