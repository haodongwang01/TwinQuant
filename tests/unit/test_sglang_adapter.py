"""CPU contracts for the optional adapter; these do not certify GPU parity."""
import json
from types import SimpleNamespace as NS

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from twinquant.integrations.sglang.checkpoint import Checkpoint
from twinquant.integrations.sglang.engine import engine_options
from twinquant.integrations.sglang.metadata import BatchMetadata
from twinquant.integrations.sglang.model import PackedDecoder, RMSNorm, SavedRoPE
from twinquant.integrations.sglang.projection import StageAIntegerLinear, scratch_rows
from twinquant.inference.linear import NativeInt4Linear
from twinquant.kernels.runtime import pack_codes


def cpu_integer(x, *, in_features, out_features, rank, bits, numerical_mode, parts,
                smoothing=None, bias=None, group_size=32, output_tile_m=None):
    # Test-only oracle: integer dot products, then ordered FP32 scale/FMA.
    def unpack(packed, columns):
        if bits == 8:
            return packed[:, :columns]
        data = torch.stack((packed & 15, packed >> 4), -1).flatten(1).to(torch.int8)
        return torch.where(data >= 8, data - 16, data)[:, :columns]

    def quant(value):
        value = value.reshape(-1, value.shape[-1]).float()
        value = F.pad(value, (0, -value.shape[-1] % group_size))
        grouped = value.reshape(value.shape[0], -1, group_size)
        scales = (grouped.abs().amax(-1) / ((1 << (bits - 1)) - 1)).clamp(min=1e-5).half()
        codes = torch.round(grouped / scales.float()[..., None]).clamp(
            -(1 << (bits - 1)), (1 << (bits - 1)) - 1).to(torch.int32)
        return codes.flatten(1), scales

    def dot(value, scales, part, columns):
        packed, ws = parts[part]
        weight = unpack(packed, columns).to(torch.int32)
        result = torch.zeros(value.shape[0], weight.shape[0], dtype=torch.float32)
        for g, start in enumerate(range(0, columns, group_size)):
            count = min(group_size, columns - start)
            integer = value[:, start:start+count] @ weight[:, start:start+count].T
            factor = scales[:, g].float()[:, None] * ws[:, g].float()[None, :]
            result = (integer.double() * factor.double() + result.double()).float()
        return result

    shape, dtype = x.shape, x.dtype
    value = x if smoothing is None else (x.float() / smoothing).to(dtype)
    q, scale = quant(value)
    h = dot(q, scale, "rtl2", in_features)
    native = numerical_mode == "qwen"
    h = h.to(dtype).half() if native else h.half()
    hq, hs = quant(h)
    low, residual = dot(hq, hs, "l1r", rank), dot(q, scale, "e", in_features)
    if native:
        low, residual = low.half().to(dtype), residual.to(dtype)
    out = low + residual
    if bias is not None:
        out = out + bias.to(out.dtype)
    return out.to(dtype).reshape(*shape[:-1], out_features)


class AttentionOracle(nn.Module):
    def __init__(self, num_heads, head_dim, scaling, num_kv_heads, layer_id):
        super().__init__()
        self.heads, self.dim, self.kv_heads = num_heads, head_dim, num_kv_heads
        self.cache = {}

    def forward(self, q, k, v, batch):
        result, offset = [], 0
        for request, count in zip(batch.request_ids, batch.lengths):
            query = q[offset:offset+count].view(count, self.heads, self.dim)
            key, value = k[offset:offset+count], v[offset:offset+count]
            previous = self.cache.get(request)
            past = 0 if previous is None else previous[0].shape[0]
            if previous is not None:
                key, value = torch.cat((previous[0], key)), torch.cat((previous[1], value))
            self.cache[request] = key, value
            key = key.repeat_interleave(self.heads // self.kv_heads, dim=1)
            value = value.repeat_interleave(self.heads // self.kv_heads, dim=1)
            mask = torch.arange(key.shape[0])[None, :] <= (past + torch.arange(count))[:, None]
            out = F.scaled_dot_product_attention(query.transpose(0, 1)[None],
                key.transpose(0, 1)[None], value.transpose(0, 1)[None], attn_mask=mask)
            result.append(out[0].transpose(0, 1).reshape(count, -1))
            offset += count
        return torch.cat(result)


@pytest.fixture(params=[("qwen3", 32), ("qwen3", 64), ("llama", 32)])
def deployment(tmp_path, request):
    from tests.sglang_helpers import model_for
    from tests.helpers import tokenizer
    from twinquant.inference.artifacts import save_inference
    from twinquant.inference.model import FrozenRotation, attach_rotation
    family, group = request.param
    dtype = torch.bfloat16 if family == "qwen3" else torch.float16
    model = model_for(family).to(dtype)
    # Set both saved static frequency copies to the same checkpoint-rounded value.
    if hasattr(model.model.rotary_emb, "original_inv_freq"):
        model.model.rotary_emb.original_inv_freq = model.model.rotary_emb.inv_freq
    if family == "qwen3":
        rotation = FrozenRotation(64, True)
        # Exact nontrivial rotation isolates decoder semantics from CPU GEMV/GEMM
        # reduction differences; arbitrary real R1 matrices require GPU acceptance.
        rotation.weight = torch.eye(64)[torch.randperm(64)] * torch.where(torch.arange(64) % 2 == 0, 1., -1.)
        attach_rotation(model, rotation)
    for layer in model.model.layers:
        for parent, name, bits in [(layer.self_attn, "q_proj", 4), (layer.mlp, "gate_proj", 8)]:
            old = getattr(parent, name)
            parts = {}
            for part, shape in {"l1r": (old.out_features, 64), "rtl2": (64, old.in_features),
                                "e": (old.out_features, old.in_features)}.items():
                codes = torch.randint(-3, 4, shape, dtype=torch.int8)
                scales = torch.full((shape[0], (shape[1] + group - 1) // group), .01).half()
                parts[part] = pack_codes(codes, bits, group_size=group), scales
            setattr(parent, name, NativeInt4Linear(old.in_features, old.out_features, 64,
                bits=bits, numerical_mode="qwen" if family == "qwen3" else "packed",
                parts=parts, smoothing=torch.linspace(.8, 1.2, old.in_features), group_size=group))
    path = tmp_path / "deployment"
    save_inference(model, tokenizer(), path, decoder="hf" if family == "qwen3" else "llama_sdpa")
    return model.eval(), path


def test_packed_prefill_and_128_teacher_forced_decode_semantics(deployment, monkeypatch):
    source, path = deployment
    monkeypatch.setattr("twinquant.kernels.projection.integer_forward", cpu_integer)
    packed = PackedDecoder(Checkpoint(path), device="cpu", attention_factory=AttentionOracle)
    ids = [torch.tensor([[2, 7, 4, 8]]), torch.tensor([[9, 3]])]
    caches = [None, None]
    with torch.no_grad():
        for step in range(129):
            lengths = [value.shape[1] for value in ids]
            positions = [torch.arange(n) if step == 0 else torch.tensor([step + initial - 1])
                         for n, initial in zip(lengths, [4, 2])]
            hidden = packed(torch.cat([x[0] for x in ids]), torch.cat(positions),
                            NS(lengths=lengths, request_ids=["a", "b"]))
            actual = packed.lm_head(hidden)
            expected = []
            for i, tokens in enumerate(ids):
                output = source(input_ids=tokens, use_cache=True, past_key_values=caches[i])
                caches[i] = output.past_key_values
                expected.append(output.logits[0])
            # CPU SDPA/model shapes may pick different GEMMs; enforce logits budget.
            expected = torch.cat(expected).float()
            relative = (actual.float() - expected).norm() / expected.norm()
            assert relative <= 1e-3
            for layer_id, layer in enumerate(packed.layers):
                for i, key in enumerate(["a", "b"]):
                    pk, pv = layer.self_attn.attn.cache[key]
                    nk, nv = caches[i].layers[layer_id].keys, caches[i].layers[layer_id].values
                    torch.testing.assert_close(pk.transpose(0, 1)[None], nk, atol=.002, rtol=.002)
                    torch.testing.assert_close(pv.transpose(0, 1)[None], nv, atol=.002, rtol=.002)
            ids = [torch.tensor([[(step * 7 + i) % 97]]) for i in range(2)]


def test_loader_preserves_storage_and_floating_layers(deployment):
    original, path = deployment
    model = PackedDecoder(Checkpoint(path), device="cpu", attention_factory=AttentionOracle)
    for i, layer in enumerate(model.layers):
        reference = original.model.layers[i]
        assert type(layer.self_attn.q_proj) is StageAIntegerLinear
        for name, tensor in layer.self_attn.q_proj.state_dict().items():
            assert torch.equal(tensor, reference.self_attn.q_proj.state_dict()[name])
        assert type(layer.mlp.down_proj) is nn.Linear
        assert torch.equal(layer.mlp.down_proj.weight, reference.mlp.down_proj.weight)
    assert not any(x.is_meta for x in (*model.parameters(), *model.buffers()))


def test_packed_decoder_defers_inverse_rotation_until_head_row_selection(deployment,monkeypatch):
    from twinquant.integrations.sglang.model import RotatedLMHead
    _,path=deployment
    monkeypatch.setattr('twinquant.kernels.projection.integer_forward',cpu_integer)
    model=PackedDecoder(Checkpoint(path),device='cpu',attention_factory=AttentionOracle)
    if model.R1 is None:
        assert type(model.lm_head) is nn.Linear
        return
    assert isinstance(model.lm_head,RotatedLMHead)
    calls=[]
    model.R1.register_forward_pre_hook(lambda module,args,kwargs:calls.append((len(args[0]),kwargs.get('transpose',False))),with_kwargs=True)
    with torch.no_grad():
        hidden=model(torch.tensor([2,7,4,8,9]),torch.arange(5),NS(lengths=[5],request_ids=['a']))
        assert calls==[(5,False)]
        logits=model.lm_head(hidden[[4]])
        assert calls==[(5,False),(1,True)]
        expected=F.linear(model.R1(hidden[[4]],transpose=True),model.lm_head.weight)
        assert torch.equal(logits,expected)


def test_corrupt_shard_rejected_before_tensor_loading(deployment):
    _, path = deployment
    checkpoint = Checkpoint(path)
    entry = checkpoint.manifest["layers"][0]
    shard = path / entry["file"]
    content = bytearray(shard.read_bytes())
    content[-1] ^= 1
    shard.write_bytes(content)
    with pytest.raises(ValueError, match="SHA256"):
        checkpoint.read(entry)


def test_checkpoint_change_and_overrides_fail_closed(deployment):
    _, path = deployment
    settings = engine_options(path)
    overrides = json.loads(settings["json_model_override_args"])
    assert settings["dtype"] == Checkpoint(path).manifest["dtype"]
    for change in ({"tp_size": 2}, {"cuda_graph_backend_decode": "cuda_graph"},
                   {"disable_radix_cache": False}, {"chunked_prefill_size": 1024},
                   {"quantization": "awq"}, {"json_model_override_args": "{}"}):
        with pytest.raises(ValueError):
            engine_options(path, **change)
    file = path / "config.json"
    file.write_text(file.read_text() + " ")
    with pytest.raises(ValueError, match="config changed"):
        Checkpoint(path, config_sha256=overrides["_twinquant_config_sha256"])


def batch(mode, lengths, *, n=None, size=None):
    return NS(forward_mode=NS(name=mode), extend_seq_lens_cpu=lengths,
              batch_size=len(lengths) if size is None else size,
              global_num_token_non_padded_cpu=sum(lengths) if n is None else n)


@pytest.mark.parametrize("length,eligible", [(1023, False), (1024, True), (1025, True)])
def test_long_prefill_uses_each_current_uncached_chunk(length, eligible):
    value = BatchMetadata.from_forward_batch(batch("EXTEND", [length, length]), 2 * length)
    assert value.long_prefill is eligible


@pytest.mark.parametrize("mode,lengths", [("EXTEND", [512] * 4), ("EXTEND", [4096, 1]),
    ("EXTEND", [1024, 1023]), ("MIXED", [4096, 1]), ("EXTEND", [0, 4096])])
def test_total_context_padding_and_mixed_do_not_confer_eligibility(mode, lengths):
    value = BatchMetadata.from_forward_batch(batch(mode, lengths), sum(lengths) + 1024)
    assert not value.long_prefill


def test_decode_valid_rows_are_distinct_from_bucket_capacity():
    metadata = BatchMetadata.from_forward_batch(batch("DECODE", [], n=3, size=4), 4)
    assert metadata.valid_rows == 3 and metadata.physical_rows == 4
    with pytest.raises(ValueError):
        BatchMetadata.from_forward_batch(batch("TARGET_VERIFY", [1024]), 1024)
    with pytest.raises(ValueError):
        BatchMetadata.from_forward_batch(batch("EXTEND", [1024], n=1), 1024)
    with pytest.raises(ValueError):
        BatchMetadata.from_forward_batch(batch("EXTEND", [torch.tensor(1024)]), 1024)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_saved_rope_and_norm_keep_rounding(dtype):
    x, w = torch.randn(17, 64).to(dtype), torch.randn(64).to(dtype)
    norm = RMSNorm(w, 1e-6)
    ref = w * (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6)).to(dtype)
    assert torch.equal(norm(x), ref)
    inv = torch.tensor([1., .0137, .0011, .00017]).to(dtype)
    cos, sin = SavedRoPE(inv, dtype)(torch.tensor([1023, 1024, 1025]))
    phase = torch.tensor([1023, 1024, 1025]).float()[:, None] * inv.float()[None, :]
    assert torch.equal(cos[:, 0], torch.cat((phase, phase), -1).cos().to(dtype))
    assert torch.equal(sin[:, 0], torch.cat((phase, phase), -1).sin().to(dtype))


def test_explicit_integer_tiles_and_bounded_chunks(monkeypatch):
    from tests.helpers import integer_projection
    old = integer_projection()
    module = StageAIntegerLinear.from_state(old.specification(), old.state_dict())
    calls = []
    monkeypatch.setattr("twinquant.integrations.sglang.projection.scratch_rows", lambda *a: 3)
    def run(x, **kwargs):
        calls.append((x.shape[0], kwargs["output_tile_m"]))
        return x[:, :67].clone()
    monkeypatch.setattr("twinquant.kernels.projection.integer_forward", run)
    x = torch.randn(8, 194).half()[:, ::2]
    assert torch.equal(module(x), x[:, :67])
    assert calls == [(3, 16), (3, 16), (2, 16)]
    assert scratch_rows(25600, 5120, 64, 8, 32, 2) > 0
    with pytest.raises(ValueError, match="scratch budget"):
        scratch_rows(25600, 5120, 64, 8, 32, 2, budget=1)


def test_optional_cache_does_not_change_native_paths(monkeypatch, tmp_path):
    from twinquant.kernels.build_cache import build_directory
    monkeypatch.delenv("TWINQUANT_EXTENSION_CACHE", raising=False)
    original = build_directory("h200_int4")
    assert original.name == "h200_int4"
    monkeypatch.setenv("TWINQUANT_EXTENSION_CACHE", str(tmp_path))
    actual = build_directory("h200_int4")
    assert actual.parent.parent == tmp_path and actual != original

def test_plugin_passes_ordinary_models_through_and_rejects_dummy(monkeypatch):
    import sys
    from twinquant.integrations.sglang.plugin import select_loader
    marker = object()
    original_calls = []
    def original(load, model):
        original_calls.append((load, model))
        return marker
    load = NS(load_format="auto")
    ordinary = NS(hf_config=NS(architectures=["Qwen3ForCausalLM"]))
    assert select_loader(original, load, ordinary) is marker
    assert original_calls == [(load, ordinary)]
    monkeypatch.setitem(sys.modules, "twinquant.integrations.sglang.loader",
                        NS(TwinQuantModelLoader=lambda value: ("twinquant", value)))
    custom = NS(hf_config=NS(architectures=["TwinQuantQwen3ForCausalLM"]), quantization=None)
    assert select_loader(original, load, custom) == ("twinquant", load)
    with pytest.raises(ValueError, match="local"):
        select_loader(original, NS(load_format="dummy"), custom)
    with pytest.raises(ValueError, match="requantization"):
        select_loader(original, load, NS(hf_config=custom.hf_config, quantization="awq"))


def test_hardware_guard_accepts_sm80_plus_and_rejects_pre_ampere(monkeypatch):
    from twinquant.integrations.sglang.compat import check_device
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (8, 9))
    assert check_device("cuda:0") == (8, 9)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (7, 5))
    with pytest.raises(RuntimeError, match="SM80"):
        check_device("cuda:0")


def test_scratch_budget_includes_native_split_workspaces():
    from twinquant.integrations.sglang.projection import NATIVE_WORKSPACE_RESERVE, SCRATCH_LIMIT
    rows = scratch_rows(25600, 5120, 64, 8, 32, 2)
    per_row = ((800 + 2) * (32 + 2) + (25600 + 5120) * 2)
    assert rows * per_row + NATIVE_WORKSPACE_RESERVE <= SCRATCH_LIMIT
    assert (rows + 1) * per_row + NATIVE_WORKSPACE_RESERVE > SCRATCH_LIMIT


@pytest.mark.gpu
@pytest.mark.parametrize('group,bits,dtype', [(g, b, d) for g in (32, 64)
                         for b in (4, 8) for d in (torch.float16, torch.bfloat16)])
def test_gpu_bounded_projection_preserves_noncontiguous_rows_and_streams(monkeypatch, group, bits, dtype):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 0):
        pytest.skip('SM80+ required')
    parts = {}
    for name, shape in {'l1r': (65, 64), 'rtl2': (64, 129), 'e': (65, 129)}.items():
        codes = torch.randint(-3, 4, shape, dtype=torch.int8, device='cuda')
        scales = torch.full((shape[0], (shape[1] + group - 1) // group), .02,
                            dtype=torch.float16, device='cuda')
        parts[name] = pack_codes(codes, bits, group_size=group), scales
    module = StageAIntegerLinear(129, 65, 64, bits=bits,
        numerical_mode='qwen' if dtype == torch.bfloat16 else 'packed',
        parts=parts, group_size=group)
    storage = torch.randn(17, 260, device='cuda', dtype=dtype)
    value = storage[:, 1:259:2]
    assert not value.is_contiguous() and value.storage_offset() == 1
    with torch.no_grad():
        expected = module(value)
        monkeypatch.setattr('twinquant.integrations.sglang.projection.scratch_rows', lambda *args: 3)
        streams = [torch.cuda.Stream(), torch.cuda.Stream()]
        actual = []
        for stream in streams:
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                actual.append(module(value))
        for stream in streams:
            torch.cuda.current_stream().wait_stream(stream)
        for result in actual:
            assert torch.equal(result, expected)


def test_loader_rejects_rank_that_fused_hidden_cannot_execute(deployment):
    _, path = deployment
    manifest = path / "twinquant.json"
    document = json.loads(manifest.read_text())
    document["layers"][0]["modules"]["self_attn.q_proj"]["rank"] = 65
    manifest.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="rank"):
        Checkpoint(path)


def test_worker_initializes_its_own_numeric_contract(monkeypatch):
    from twinquant.integrations.sglang.numerics import configure_worker, prepare_environment
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    tf32 = torch.backends.cuda.matmul.allow_tf32
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    try:
        torch.use_deterministic_algorithms(False)
        torch.backends.cuda.matmul.allow_tf32 = True
        report = configure_worker()
        assert report["deterministic_algorithms"] is True
        assert report["deterministic_warn_only"] is False
        assert report["allow_tf32"] is False
        assert report["cublas_workspace_config"] == ":4096:8"
        monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":16:8")
        with pytest.raises(RuntimeError, match="rebuild"):
            prepare_environment()
    finally:
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
        torch.backends.cuda.matmul.allow_tf32 = tf32


def test_default_uses_framework_selection_and_official_arithmetic(deployment):
    _, path = deployment
    settings = engine_options(path)
    assert settings["attention_backend"] is None
    assert json.loads(settings["json_model_override_args"])["_twinquant_attention_profile"] == "upstream"
    assert "_twinquant_validation" not in json.loads(settings["json_model_override_args"])
    upstream = engine_options(path, attention_backend="flashinfer")
    assert json.loads(upstream["json_model_override_args"])["_twinquant_attention_profile"] == "upstream"
    with pytest.raises(ValueError, match="requires FA3"):
        engine_options(path, attention_backend="flashinfer", attention_profile="g95")


def test_create_engine_forwards_explicit_attention_profile(monkeypatch):
    import sys
    from twinquant.integrations.sglang import engine
    received = {}
    def options(path, **kwargs):
        received.update(kwargs)
        return {"model_path": path}
    monkeypatch.setattr(engine, "engine_options", options)
    monkeypatch.setattr(engine, "check_runtime", lambda: None)
    monkeypatch.setattr(engine, "check_device", lambda device: None)
    monkeypatch.setattr(engine, "enable", lambda: None)
    monkeypatch.setitem(sys.modules, "sglang", NS(Engine=lambda **kwargs: kwargs))
    result = engine.create_engine("test-checkpoint", attention_profile="upstream")
    assert received["attention_profile"] == "upstream"
    assert result["model_path"] == "test-checkpoint"


def test_rmsnorm_preserves_saved_norm_weights_and_optional_fp32_multiply():
    torch.manual_seed(31)
    x = torch.randn(19, 64).bfloat16()
    w = torch.randn(64).bfloat16()
    ordinary = RMSNorm(w.clone(), 1e-6)
    candidate = RMSNorm(w.clone(), 1e-6, weight_multiply_fp32=True)
    fp = x.float()
    norm = fp * torch.rsqrt(fp.square().mean(-1, keepdim=True) + 1e-6)
    assert torch.equal(ordinary(x), w * norm.bfloat16())
    assert torch.equal(candidate(x), (w.float() * norm).bfloat16())
    assert torch.equal(ordinary.weight, candidate.weight)
    assert not torch.equal(ordinary(x), candidate(x))


def test_compatibility_default_fixes_actual_splits_and_official_control_stays_auto(deployment):
    _,path=deployment
    default=json.loads(engine_options(path)['json_model_override_args'])
    exact=json.loads(engine_options(path,attention_profile='g95',attention_split_policy='g95_exact')['json_model_override_args'])
    official=json.loads(engine_options(path,attention_profile='upstream')['json_model_override_args'])
    assert default==official
    assert exact['_twinquant_attention_split_policy']=='g95_exact'
    assert official['_twinquant_attention_split_policy']=='auto'


def test_official_phase_overrides_and_historical_profile_are_explicit(deployment):
    _, path = deployment
    value = engine_options(path, prefill_attention_backend="fa3", decode_attention_backend="flashinfer")
    assert value["prefill_attention_backend"] == "fa3"
    assert value["decode_attention_backend"] == "flashinfer"
    overrides = json.loads(value["json_model_override_args"])
    assert overrides["_twinquant_execution_contract"] == "sglang_e2e_v2"
    assert overrides["_twinquant_attention_split_policy"] == "auto"
    with pytest.raises(ValueError, match="both phases"):
        engine_options(path, attention_profile="g95", decode_attention_backend="flashinfer")


def test_scoring_requires_prefix_reuse_disabled(deployment, tmp_path):
    _, path = deployment
    with pytest.raises(ValueError, match="prefix reuse disabled"):
        engine_options(
            path, _development=True, execution_profile="service",
            disable_radix_cache=False, scoring={"directory": str(tmp_path)},
        )


def test_server_development_profile_is_explicit_in_dry_run(deployment,capsys):
    from twinquant.integrations.sglang.__main__ import main
    _,path=deployment
    base=['--model-path',str(path),'--execution-profile','service','--dry-run']
    with pytest.raises(ValueError,match='no qualified'):
        main(base)
    main(base+['--development'])
    settings=json.loads(capsys.readouterr().out)
    assert settings['cuda_graph_backend_decode']=='full'
    assert settings['chunked_prefill_size']==1024
    assert settings['disable_radix_cache'] is True
    assert json.loads(settings['json_model_override_args'])['_twinquant_development'] is True


def test_adaptive_profile_and_native_sglang_launcher_hook(deployment, monkeypatch, tmp_path):
    from twinquant.integrations.sglang.execution import ADAPTIVE_DECODE_BUCKETS
    from twinquant.integrations.sglang.plugin import prepare_server_args

    _, path = deployment
    checkpoint = Checkpoint(path)
    settings = engine_options(path, execution_profile="adaptive")
    assert settings["cuda_graph_backend_decode"] == "full"
    assert tuple(settings["cuda_graph_bs_decode"]) == ADAPTIVE_DECODE_BUCKETS
    assert settings["chunked_prefill_size"] == 8192
    overrides = json.loads(settings["json_model_override_args"])
    assert overrides["_twinquant_execution_profile"] == "adaptive"
    expected_r1 = (
        "embedding_head"
        if checkpoint.config.get("model_type") == "qwen3" and not checkpoint.config.get("tie_word_embeddings", False)
        else "none"
    )
    assert overrides["_twinquant_r1_fusion"]["effective"] == expected_r1

    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    monkeypatch.delenv("SGLANG_EXTERNAL_MODEL_PACKAGE", raising=False)
    monkeypatch.setattr("twinquant.integrations.sglang.compat.check_device", lambda device: (8, 9))

    ordinary_dir = tmp_path / "bf16_model"
    ordinary_dir.mkdir()
    (ordinary_dir / "config.json").write_text('{"model_type": "qwen3"}\n')
    ordinary = NS(model_path=str(ordinary_dir), json_model_override_args="{}")
    assert prepare_server_args(lambda s: "ok", ordinary) == "ok"
    assert ordinary.json_model_override_args == "{}"

    native = NS(
        model_path=str(path),
        dtype="auto",
        kv_cache_dtype="auto",
        load_format="auto",
        trust_remote_code=False,
        tp_size=1,
        pp_size=1,
        dp_size=1,
        quantization=None,
        disable_cuda_graph=False,
        disable_decode_cuda_graph=False,
        cuda_graph_backend_decode=None,
        cuda_graph_backend_prefill=None,
        cuda_graph_bs_decode=None,
        cuda_graph_max_bs_decode=None,
        disable_radix_cache=False,
        disable_overlap_schedule=False,
        chunked_prefill_size=None,
        enable_mixed_chunk=False,
        attention_backend=None,
        prefill_attention_backend=None,
        decode_attention_backend=None,
        json_model_override_args="{}",
    )
    assert prepare_server_args(lambda s: "resolved", native) == "resolved"
    assert native.cuda_graph_backend_decode == "full"
    assert tuple(native.cuda_graph_bs_decode) == ADAPTIVE_DECODE_BUCKETS
    assert native.disable_radix_cache is True
    assert native.disable_overlap_schedule is False
    native_overrides = json.loads(native.json_model_override_args)
    assert native_overrides["architectures"] == [checkpoint.architecture]
    assert native_overrides["_twinquant_execution_profile"] == "adaptive"

    eager_cli = NS(
        **{
            **native.__dict__,
            "dtype": "auto",
            "chunked_prefill_size": None,
            "cuda_graph_backend_decode": None,
            "cuda_graph_bs_decode": None,
            "cuda_graph_max_bs_decode": None,
            "json_model_override_args": "{}",
            "disable_cuda_graph": True,
        }
    )
    assert prepare_server_args(lambda s: "eager", eager_cli) == "eager"
    assert eager_cli.cuda_graph_backend_decode == "disabled"
    assert json.loads(eager_cli.json_model_override_args)["_twinquant_execution_profile"] == "eager"

    bad_tp = NS(**{**eager_cli.__dict__, "disable_cuda_graph": False, "json_model_override_args": "{}", "tp_size": 2})
    with pytest.raises(ValueError, match="tp_size=1"):
        prepare_server_args(lambda s: s, bad_tp)
