"""A captured graph cannot replay kernels from another autocast context."""
import pytest
import torch

from twinquant.evaluation.graph import ExactGraph


@pytest.mark.gpu
@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
@torch.no_grad()
def test_autocast_clears_existing_graph_and_retains_eager_dtype(dtype):
    torch.manual_seed(91523)
    model = torch.nn.Linear(32, 32).cuda().eval().requires_grad_(False)
    inputs = torch.randn(4, 32, device='cuda')
    graph = ExactGraph(model, model, min_calls=1, headroom_bytes=0)
    try:
        graph(inputs)
        assert torch.equal(graph(inputs), model(inputs))
        assert graph.stats()['captures'] == graph.stats()['replays'] == 1
        with torch.autocast('cuda', dtype=dtype):
            for _ in range(2):
                expected, actual = model(inputs), graph(inputs)
                assert actual.dtype == expected.dtype == dtype
                assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
                assert not graph.graphs
        assert graph.stats()['unsupported_calls'] == 2
        actual = graph(inputs)
        assert actual.dtype == torch.float32 and torch.equal(actual, model(inputs))
        assert graph.stats()['captures'] == 2
    finally:
        graph.clear()


@pytest.mark.gpu
@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
@torch.no_grad()
def test_autocast_first_calls_do_not_capture_or_leak_context(dtype):
    model = torch.nn.Linear(32, 32).cuda().eval().requires_grad_(False)
    inputs = torch.randn(4, 32, device='cuda')
    graph = ExactGraph(model, model, min_calls=1, headroom_bytes=0)
    try:
        with torch.autocast('cuda', dtype=dtype):
            for _ in range(2):
                expected, actual = model(inputs), graph(inputs)
                assert actual.dtype == expected.dtype == dtype
                assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
        assert graph.stats().get('captures', 0) == 0 and not graph.graphs
        assert graph.stats()['unsupported_calls'] == 2
        graph(inputs)
        assert torch.equal(graph(inputs), model(inputs))
        assert graph.stats()['captures'] == graph.stats()['replays'] == 1
    finally:
        graph.clear()
