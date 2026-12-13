"""Reusable tiny models and synthetic evaluation records."""

import torch
from transformers import (Qwen3Config, Qwen3ForCausalLM, LlamaConfig, LlamaForCausalLM,
                          Qwen3MoeConfig, Qwen3MoeForCausalLM)
from twinquant.training.modeling import adapt_model, iter_linears
from twinquant.training.stages.rotation.distributed import configure_trainables
from twinquant.training.stages.gptq.reconstruction import fold_layer
from twinquant.evaluation.shards import shard_samples, aggregate_samples, document_hash


def native_moe(depth=2, experts=4):
    torch.manual_seed(17)
    config = Qwen3MoeConfig(
        vocab_size=128, hidden_size=128, intermediate_size=256,
        moe_intermediate_size=128, num_hidden_layers=depth,
        num_attention_heads=4, num_key_value_heads=2, head_dim=32,
        num_experts=experts, num_experts_per_tok=2,
        max_position_embeddings=256, tie_word_embeddings=False,
    )
    config._attn_implementation = "sdpa"
    return Qwen3MoeForCausalLM(config).float().eval().requires_grad_(False)


def tiny(group_size=32):
    torch.manual_seed(11)
    config = Qwen3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
    )
    config._attn_implementation = "sdpa"
    native = Qwen3ForCausalLM(config).bfloat16().eval()
    # Real HF loading keeps nonpersistent RoPE frequencies in FP32.
    from twinquant.adapters import get_adapter

    get_adapter("qwen3").restore_buffers(native)
    model = adapt_model(native, group_size=group_size)
    for _, module in iter_linears(model):
        module.initialize_scales()
    configure_trainables(model, "frozen")
    return model


@torch.no_grad()
def transforms(model):
    model.R1.weight.copy_(torch.linalg.qr(torch.randn_like(model.R1.weight))[0])
    layer = model.model.layers[0]
    layer.self_attn.R2.weight.copy_(
        torch.linalg.qr(torch.randn_like(layer.self_attn.R2.weight))[0]
    )
    layer.smooth_attn.log_delta.normal_(0, 0.2)
    layer.smooth_mlp.log_delta.normal_(0, 0.2)
    for _, module in iter_linears(model):
        module.R.Q.copy_(torch.linalg.qr(torch.randn_like(module.R.Q))[0])
        module.R.A.normal_(0, 0.01)
        module.R.log_alpha.fill_(0.05)


def effective(depth=2, family="qwen3", group_size=32):
    torch.manual_seed(71)
    cls, model_cls = (
        (Qwen3Config, Qwen3ForCausalLM)
        if family == "qwen3"
        else (LlamaConfig, LlamaForCausalLM)
    )
    extras = {}
    if family == "qwen3_moe":
        cls, model_cls = Qwen3MoeConfig, Qwen3MoeForCausalLM
        extras = dict(moe_intermediate_size=128, num_experts=4, num_experts_per_tok=2)
    config = cls(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=depth,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        **extras,
    )
    config._attn_implementation = "sdpa"
    native = model_cls(config).bfloat16().eval()
    from twinquant.adapters import get_adapter

    get_adapter(family).restore_buffers(native)
    model = adapt_model(native, group_size=group_size)
    for layer in model.model.layers:
        with torch.no_grad():
            layer.smooth_attn.log_delta.normal_(0, 0.15)
            layer.smooth_mlp.log_delta.normal_(0, 0.15)
            for _, m in iter_linears(layer):
                m.R.Q.copy_(torch.linalg.qr(torch.randn_like(m.R.Q))[0])
                m.R.A.normal_(0, 0.01)
        fold_layer(layer, 0)
    model.config.weight_coordinates = "effective"
    configure_trainables(model, "frozen")
    return model.eval()


class Task:
    def __init__(self):
        self.eval_docs = [{"text": f"document {i}"} for i in range(11)]

    def aggregation(self):
        from lm_eval.api.metrics import mean, perplexity

        return {"acc": mean, "perplexity": perplexity}


def payload(task, index, count):
    sample_ids, shard = shard_samples(task, "lambada_openai", f"{index}/{count}")
    records = [
        {
            "doc_id": i,
            "doc": task.eval_docs[i],
            "doc_hash": document_hash(task.eval_docs[i]),
            "prompt_hash": "prompt",
            "target_hash": "target",
            "filter": "none",
            "metrics": ["acc", "perplexity"],
            "acc": float(i % 3 == 0),
            "perplexity": -float((i + 1) ** 2) / 40,
        }
        for i in sample_ids["lambada_openai"]
    ]
    result = {
        "results": {"lambada_openai": aggregate_samples(task, records)},
        "n-samples": {"lambada_openai": {"original": 11, "effective": len(records)}},
        "samples": {"lambada_openai": records},
        "versions": {"lambada_openai": 1},
        "configs": {"lambada_openai": {"task": "lambada_openai"}},
    }
    return result, {
        "sample_shard": shard,
        "limit": None,
        "tasks": "lambada_openai",
        "deployment": {"manifest_sha256": "a"},
    }


def window_blocks(count=4, length=16):
    return [
        {
            "input_ids": [(j + 7 * i) % 128 for j in range(length)],
            "labels": [(j + 7 * i) % 128 for j in range(length)],
            "source": "longalign" if i % 4 == 3 else "wikitext",
        }
        for i in range(count)
    ]


class WindowTargets:
    def __init__(self, rows):
        generator = torch.Generator().manual_seed(13)
        self.values = [
            torch.randn(1, len(b["input_ids"]), 128, generator=generator) for b in rows
        ]

    def target(self, block, index, device):
        return self.values[index].to(device)


def tokenizer():
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast

    return PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(
            models.WordLevel({str(i): i for i in range(128)}, unk_token="0")
        ),
        unk_token="0",
        eos_token="1",
        pad_token="2",
    )


def native_model(family="qwen3", depth=1):
    from transformers import (
        Qwen3Config,
        Qwen3ForCausalLM,
        LlamaConfig,
        LlamaForCausalLM,
    )

    config, cls = (
        (Qwen3Config, Qwen3ForCausalLM)
        if family == "qwen3"
        else (LlamaConfig, LlamaForCausalLM)
    )
    extras = {}
    if family == "qwen3_moe":
        config, cls = Qwen3MoeConfig, Qwen3MoeForCausalLM
        extras = dict(moe_intermediate_size=128, num_experts=4, num_experts_per_tok=2)
    cfg = config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=depth,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        **extras,
    )
    cfg._attn_implementation = "sdpa"
    return cls(cfg).eval().requires_grad_(False)


def deployment_model(family="qwen3", depth=1, group_size=32):
    from twinquant.exporting.convert import materialize_integer

    return (
        materialize_integer(effective(family=family, depth=depth, group_size=group_size))
        .eval()
        .requires_grad_(False)
    )


def window_config():
    from twinquant.training.stages.qat import TransformTrainingConfig

    return TransformTrainingConfig(
        window_size=1,
        steps=2,
        interval=1,
        ce_weight=1.0,
        kl_weight=0.1,
        temperature=1.0,
        teacher_mode="full",
        maximum_longalign_increase=0.01,
    )


def integer_projection(bits=4, group_size=32):
    """Construct signed GS32 integer weights directly, including ragged tails."""
    from twinquant.inference.linear import NativeInt4Linear
    from twinquant.kernels.runtime import pack_codes

    parts = {}
    limit = 1 << (bits - 1)
    for part, shape in {"l1r": (67, 64), "rtl2": (64, 97), "e": (67, 97)}.items():
        codes = torch.randint(-limit, limit, shape, dtype=torch.int8)
        scales = (torch.rand(shape[0], (shape[1] + group_size - 1) // group_size) * 0.01 + 0.001).half()
        parts[part] = pack_codes(codes, bits, group_size=group_size), scales
    return NativeInt4Linear(
        97,
        67,
        64,
        bits=bits,
        numerical_mode="packed",
        parts=parts,
        bias=torch.randn(67).float(),
        group_size=group_size,
    )


def integer_experts(count=7, hidden=96, intermediate=160, rank=64, down_bits=8, mode="qwen"):
    """Build routing fixtures directly from signed codes and FP16 GS32 scales."""
    from twinquant.adapters.moe import Expert, Experts
    from twinquant.inference.linear import NativeInt4Linear
    from twinquant.kernels.runtime import pack_codes

    smooth = torch.rand(hidden) + 0.5
    experts = []
    for _ in range(count):
        expert = Expert(torch.empty(intermediate, hidden), torch.empty(intermediate, hidden), torch.empty(hidden, intermediate))
        for name in ("gate_proj", "up_proj", "down_proj"):
            down = name == "down_proj"
            n, k = (hidden, intermediate) if down else (intermediate, hidden)
            bits = down_bits if down else 4
            limit = 1 << (bits - 1)
            parts = {}
            for part, shape in {"l1r": (n, rank), "rtl2": (rank, k), "e": (n, k)}.items():
                codes = torch.randint(-limit, limit, shape, dtype=torch.int8)
                scales = (torch.rand(shape[0], shape[1] // 32) * 0.01 / limit + 0.0001).half()
                parts[part] = pack_codes(codes, bits), scales
            setattr(expert, name, NativeInt4Linear(
                k, n, rank, bits=bits, numerical_mode=mode, parts=parts,
                smoothing=None if down else smooth, bias=torch.randn(n) * 0.02,
            ))
        experts.append(expert)
    return Experts(experts).eval()


def sibling_native(k, n, *, bits=4, group_size=32, dtype=torch.float16,
           mode='packed', device='cpu', smoothing=None, seed=19):
    from twinquant.inference.linear import NativeInt4Linear
    from twinquant.kernels import runtime

    generator = torch.Generator().manual_seed(seed)
    rank = 64
    parts = {}
    limit = 1 << (bits-1)
    for name, rows, columns in (('rtl2', rank, k), ('l1r', n, rank), ('e', n, k)):
        codes = torch.randint(-limit, limit, (rows, columns), generator=generator, dtype=torch.int8)
        packed = runtime.pack_codes(codes, bits, group_size=group_size).to(device)
        scales = (torch.rand(rows, (columns+group_size-1)//group_size, generator=generator)*.002+.0002).half().to(device)
        parts[name] = packed, scales
    module = NativeInt4Linear(k, n, rank, bits=bits, numerical_mode=mode, parts=parts,
        smoothing=smoothing, bias=torch.linspace(-.01, .01, n, device=device), group_size=group_size)
    return module.to(dtype=dtype).eval()



def sibling_parent(family='llama', kind='mlp', *, device='cpu', dtype=torch.float16):
    from transformers import Qwen3Config, LlamaConfig
    from transformers.models.qwen3.modeling_qwen3 import Qwen3Attention, Qwen3MLP
    from twinquant.inference.llama import Attention, MLP
    config_type = Qwen3Config if family == 'qwen3' else LlamaConfig
    config = config_type(hidden_size=128, intermediate_size=192, num_hidden_layers=1,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=32)
    if family == 'llama':
        config.rope_scaling = {'rope_type': 'llama3', 'factor': 8., 'low_freq_factor': 1.,
                               'high_freq_factor': 4., 'original_max_position_embeddings': 8192}
        config.rope_parameters = {**config.rope_scaling, 'rope_theta': 500000.}
    config._attn_implementation = 'sdpa'
    if kind == 'mlp':
        parent = (Qwen3MLP if family == 'qwen3' else MLP)(config)
        names = ('gate_proj', 'up_proj')
    else:
        parent = Qwen3Attention(config, 0) if family == 'qwen3' else Attention(config)
        names = ('q_proj', 'k_proj', 'v_proj')
    for index, name in enumerate(names):
        old = getattr(parent, name)
        setattr(parent, name, sibling_native(old.in_features, old.out_features, device=device,
                                    dtype=dtype, mode='qwen' if family == 'qwen3' else 'packed', seed=19+index))
    parent.to(device=device, dtype=dtype).eval().requires_grad_(False)
    model = torch.nn.Module()
    model.config = config
    model.parent = parent
    return model.eval()


def unpack_integer(q, bits, k):
    if bits == 8:
        return q[:, :k]
    values = torch.stack((q & 15, q >> 4), dim=-1).flatten(1).to(torch.int8)
    return torch.where(values >= 8, values - 16, values)[:, :k]



def integer_operands(m, n, k, bits, group_size=32):
    rng = torch.Generator().manual_seed(529 + bits)
    limit = 1 << (bits - 1)
    x = torch.randint(-limit, limit, (m, k), dtype=torch.int8, generator=rng)
    w = torch.randint(-limit, limit, (n, k), dtype=torch.int8, generator=rng)
    g = (k + group_size - 1) // group_size
    xs = (torch.rand(m, g, generator=rng) * .12 + .001).half()
    ws = (torch.rand(n, g, generator=rng) * .08 + .001).half()
    return x, xs, w, ws



def integer_oracle(x, xs, w, ws, group_size=32):
    """FP64 exact integer dots and one rounded FP32 FMA per K group."""
    out = torch.zeros(x.shape[0], w.shape[0], dtype=torch.float32)
    for g, start in enumerate(range(0, x.shape[1], group_size)):
        dot = x[:, start:start + group_size].double() @ w[:, start:start + group_size].double().T
        scale = xs[:, g].float()[:, None] * ws[:, g].float()[None, :]
        out = (dot * scale.double() + out.double()).float()
    return out
