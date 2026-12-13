"""Grouped integer routing, cast boundaries and fresh-route graph replay."""

import pytest
import torch

from tests.helpers import integer_experts
from twinquant.inference.moe import GroupedExperts


def routes(tokens, experts, topk, dtype, *, skew=False):
    logits = torch.randn(tokens, experts, device="cuda")
    if skew:
        logits[:, topk:] -= 100
    weights, indices = logits.softmax(-1).topk(topk, dim=-1)
    weights = (weights / weights.sum(-1, keepdim=True)).to(dtype)
    return indices, weights


@pytest.mark.gpu
@pytest.mark.parametrize("tokens", [1, 33, 257])
@pytest.mark.parametrize("down_bits,mode,dtype", [
    (4, "qwen", torch.bfloat16), (8, "qwen", torch.bfloat16),
    (8, "qwen", torch.float16), (8, "packed", torch.float16),
])
def test_grouped_experts_match_separate_integer_reference(tokens, down_bits, mode, dtype):
    torch.manual_seed(281)
    reference = integer_experts(down_bits=down_bits, mode=mode).cuda().eval()
    grouped = GroupedExperts(reference).eval().prepare()
    x = torch.randn(tokens, 96, dtype=dtype, device="cuda")
    with torch.inference_mode():
        for skew in (False, True):
            indices, weights = routes(tokens, 7, 3, dtype, skew=skew)
            expected = reference(x, indices, weights)
            actual = grouped(x, indices, weights)
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            grouped.fuse_activation = False
            torch.testing.assert_close(grouped(x, indices, weights), expected, atol=0, rtol=0)
            grouped.fuse_activation = True
            # Chunk boundaries and arbitrary positive batches cannot alter a
            # token's integer computation or weighted accumulation order.
            grouped.chunk_tokens = 17
            torch.testing.assert_close(grouped(x, indices, weights), expected, atol=0, rtol=0)
            grouped.chunk_tokens = 8192


@pytest.mark.gpu
def test_grouped_graph_replay_resets_routes_and_obeys_capacity():
    torch.manual_seed(219)
    reference = integer_experts(count=128, hidden=64, intermediate=64).cuda().eval()
    grouped = GroupedExperts(reference).eval().prepare()
    x = torch.randn(257, 64, dtype=torch.bfloat16, device="cuda")
    ids, weights = routes(len(x), 128, 8, x.dtype)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.inference_mode(), torch.cuda.stream(stream):
        for _ in range(3):
            grouped(x, ids, weights)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.inference_mode(), torch.cuda.graph(graph, stream=stream):
        actual = grouped(x, ids, weights)
    with torch.inference_mode():
        for skew in (True, False, True):
            x.normal_()
            new_ids, new_weights = routes(len(x), 128, 8, x.dtype, skew=skew)
            ids.copy_(new_ids)
            weights.copy_(new_weights)
            expected = reference(x, ids, weights)
            graph.replay()
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.gpu
def test_grouped_descriptor_lifetime_and_serialization():
    reference = integer_experts().cuda().eval()
    grouped = GroupedExperts(reference).eval().prepare()
    assert grouped.state_dict().keys() == reference.state_dict().keys()
    grouped.cpu()
    assert grouped._descriptors is None
    grouped.cuda().prepare()
    grouped.load_state_dict(reference.state_dict(), assign=True)
    assert grouped._descriptors is None
    grouped.prepare()
    x = torch.randn(3, 96, dtype=torch.bfloat16, device="cuda")
    ids, weights = routes(len(x), 7, 3, x.dtype)
    with torch.inference_mode():
        torch.testing.assert_close(grouped(x, ids, weights), reference(x, ids, weights), atol=0, rtol=0)


@pytest.mark.gpu
@torch.no_grad()
def test_moe_graph_guard_tracks_expert_weight_versions():
    from tests.helpers import deployment_model
    from twinquant.evaluation.graph import ExactGraph
    from twinquant.evaluation.numerics import SequenceLinears

    model = deployment_model(family="qwen3_moe", depth=1).cuda().eval()
    call = lambda ids: model(ids, use_cache=False).logits
    graph = ExactGraph(model, call, min_calls=1, headroom_bytes=0)
    ids = torch.arange(3, 20, device="cuda")[None].expand(3, -1).contiguous()
    with SequenceLinears(model).bind([17, 17, 17]):
        graph(ids)
        assert torch.equal(graph(ids + 1), call(ids + 1))
        model.model.layers[0].mlp.experts[0].gate_proj.e_qweight.add_(16)
        assert torch.equal(graph(ids), call(ids))
    assert graph.stats()["invalidations"] == 1
    graph.clear()


@pytest.mark.gpu
def test_native_graph_signature_detects_storage_and_gradient_changes():
    from twinquant.kernels.runtime import tensor_signature

    a, b = torch.ones(3, device="cuda"), torch.ones(4, device="cuda")
    initial, flags = tensor_signature([a, b])
    assert flags == 0 and tensor_signature([a, b])[0] == initial
    a.add_(1)
    updated = tensor_signature([a, b])[0]
    assert updated != initial
    a.data = torch.zeros_like(a)
    assert tensor_signature([a, b])[0] != updated
    b.requires_grad_(True)
    assert tensor_signature([a, b])[1] == 2
    assert tensor_signature([a, b.cpu()])[1] == 3


@pytest.mark.gpu
@torch.no_grad()
def test_grouped_model_graph_and_sequence_local_batches():
    from tests.helpers import deployment_model
    from twinquant.adapters.moe import Experts
    from twinquant.evaluation.graph import ExactGraph
    from twinquant.evaluation.numerics import SequenceLinears
    from twinquant.inference.moe import install_grouped_experts

    model = deployment_model(family="qwen3_moe", depth=2).cuda().eval()
    for layer in model.model.layers:
        layer.mlp.experts = Experts(list(layer.mlp.experts)).eval()
    ids = torch.randint(0, 128, (3, 17), device="cuda")
    expected = model(ids, use_cache=False).logits
    install_grouped_experts(model)
    torch.testing.assert_close(model(ids, use_cache=False).logits, expected, rtol=0, atol=0)
    call = lambda tokens: model(tokens, use_cache=False).logits
    runner = ExactGraph(model, call, min_calls=1, headroom_bytes=0, max_graphs=1)
    for batch in (3, 1, 7):
        tokens = torch.randint(0, 128, (batch, 17), device="cuda")
        for offset in (0, 1):
            value = (tokens + offset) % 128
            torch.testing.assert_close(runner(value), call(value), rtol=0, atol=0)
    assert runner.stats().get("replays", 0) >= 3
    assert runner.stats().get("capture_failures", 0) == 0
    runner.clear()
    lengths = (17, 11, 7)
    singles = [call(ids[i:i + 1, :length]) for i, length in enumerate(lengths)]
    with SequenceLinears(model).bind(lengths):
        batched = call(ids)
    for i, length in enumerate(lengths):
        torch.testing.assert_close(batched[i:i + 1, :length], singles[i], rtol=0, atol=0)


@pytest.mark.gpu
@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("rows,columns", [(17, 65), (129, 256), (65, 273)])
def test_fused_gptq_column_feedback_preserves_masters_and_codes(bits, rows, columns):
    from twinquant.training.quantization.gptq import GPTQ

    torch.manual_seed(631)
    x = torch.randn(97, columns, device="cuda")
    x[:, 0] = 0
    weight = torch.randn(rows, columns, device="cuda") * .03
    reference = GPTQ(columns, x.device)
    reference.add_batch(x)
    reference._factor()
    fused = GPTQ(columns, x.device, fused_columns=True)
    fused.tokens = reference.tokens
    fused.dead = reference.dead.clone()
    fused.inverse_factor = reference.inverse_factor.clone()
    a, b = reference.quantize(weight, bits=bits), fused.quantize(weight, bits=bits)
    for name in ("master", "weight", "scales"):
        torch.testing.assert_close(getattr(a, name), getattr(b, name), rtol=0, atol=0)
    assert a.dead_columns == b.dead_columns == 1
    assert a.error == pytest.approx(b.error, rel=2e-6)
