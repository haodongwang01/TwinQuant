"""Shared QKV: strided inputs, independent outputs and Graphs on two streams."""
import pytest
import torch

from tests.sglang_helpers import projection
from twinquant.integrations.sglang.shared_projection import SharedProjection
from twinquant.kernels.workspace import IntegerWorkspace, workspace_scope


@pytest.mark.gpu
@pytest.mark.parametrize('group', [32, 64])
@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
@pytest.mark.parametrize('rows', [4, 32])
def test_shared_qkv_buffered_graphs_preserve_independent_outputs(group, dtype, rows):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 0):
        pytest.skip('SM80+')
    torch.manual_seed(1123)
    modules = [projection(group, 4, dtype, 'cuda') for _ in range(3)]
    operation = SharedProjection(modules)
    workspace = IntegerWorkspace()
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    inputs = [torch.randn(rows, 260, dtype=dtype, device='cuda')[:, 1:259:2] for _ in streams]
    results = []
    graphs = []
    with torch.inference_mode():
        for stream, value in zip(streams, inputs):
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream), workspace_scope(workspace):
                actual = operation(value)
                assert len({item.data_ptr() for item in actual}) == 3
                results.append(actual)
        assert all(results[0][i].data_ptr() != results[1][i].data_ptr() for i in range(3))
        workspace.freeze()
        prepared = workspace.preparations
        for stream, value in zip(streams, inputs):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.stream(stream), workspace_scope(workspace):
                with torch.cuda.graph(graph, stream=stream):
                    actual = operation(value)
            graphs.append((graph, actual))
        references = []
        for stream, value, (graph, actual) in zip(streams, inputs, graphs):
            with torch.cuda.stream(stream):
                value.mul_(0.73)
                references.append(tuple(module(value) for module in modules))
                graph.replay()
        for stream in streams:
            torch.cuda.current_stream().wait_stream(stream)
        # Compare only after both streams have been enqueued: a host-side equal
        # inside the replay loop would serialize the very overlap being tested.
        for (_, actual), expected in zip(graphs, references, strict=True):
            assert all(torch.equal(a, b) for a, b in zip(actual, expected, strict=True))
        assert workspace.preparations == prepared and 0 < workspace.nbytes < 512 * 1024**2
