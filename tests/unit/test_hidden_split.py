"""Future split-hidden regressions against separate GEMM/cast/quantization."""
import pytest
import torch

from twinquant.kernels.runtime import (
    grouped_gemm, lowrank_hidden, pack_codes, quantize_pack,
)


def operands(rows, groups, bits, group_size, rank=64):
    torch.manual_seed(54013)
    width = groups * group_size - 3
    limit = 1 << (bits - 1)
    codes = [torch.randint(-limit, limit, (count, width), device='cuda', dtype=torch.int8)
             for count in (rows, rank)]
    for value in codes:
        if value.shape[0]:
            value[0] = -limit
    x, weight = [pack_codes(value, bits, group_size=group_size) for value in codes]
    xs, ws = [(torch.rand(count, groups, device='cuda')*.003+.0002).half()
              for count in (rows, rank)]
    return x, xs, weight, ws, width


def oracle(data, bits, group_size, bfloat, rank=64):
    x, xs, weight, ws, width = data
    value = grouped_gemm(x, xs, weight, ws, bits=bits, n=rank, k=width,
                         output_dtype=torch.bfloat16 if bfloat else torch.float16,
                         group_size=group_size).half()
    return quantize_pack(value, bits=bits, group_size=group_size)


def actual(data, bits, group_size, bfloat, rank=64):
    x, xs, weight, ws, width = data
    return lowrank_hidden(x, xs, weight, ws, bits=bits, k=width, rank=rank,
                          native_casts=bfloat, input_dtype=torch.bfloat16 if bfloat else torch.float16,
                          group_size=group_size)


def exact(left, right):
    assert torch.equal(left[0], right[0])
    assert torch.equal(left[1].view(torch.int16), right[1].view(torch.int16))


@pytest.mark.gpu
@pytest.mark.parametrize('group_size', [32, 64])
@pytest.mark.parametrize('bits', [4, 8])
@pytest.mark.parametrize('bfloat', [False, True])
@pytest.mark.parametrize('rows,groups', [(1,31), (3,32), (7,33), (16,37), (17,38),
                                        (32,65), (64,128), (128,160), (129,160)])
@torch.no_grad()
def test_split_hidden_matches_separate_oracle(rows, groups, bits, group_size, bfloat):
    data = operands(rows, groups, bits, group_size)
    exact(actual(data, bits, group_size, bfloat), oracle(data, bits, group_size, bfloat))


@pytest.mark.gpu
@pytest.mark.parametrize('group_size', [32, 64])
@pytest.mark.parametrize('bits', [4, 8])
@pytest.mark.parametrize('bfloat', [False, True])
@torch.no_grad()
def test_split_hidden_nonfinite_scale_semantics(bits, group_size, bfloat):
    data = operands(7, 37, bits, group_size)
    x, xs, weight, ws, width = data
    xs[0, 0], ws[0, 0] = 0., float('inf')
    xs[1, 1], ws[1, 1] = float('inf'), 0.
    ws[2, 2] = float('nan')
    xs[2, 2] = torch.ones((), device='cuda', dtype=torch.int16).view(torch.float16)
    ws[3, 3] = -xs[2, 2]
    exact(actual(data, bits, group_size, bfloat), oracle(data, bits, group_size, bfloat))


@pytest.mark.gpu
@pytest.mark.parametrize('group_size', [32, 64])
@pytest.mark.parametrize('bits', [4, 8])
@torch.no_grad()
def test_split_hidden_graph_changes_and_cross_stream(bits, group_size):
    data = operands(17, 38, bits, group_size)
    call = lambda: actual(data, bits, group_size, True)
    for _ in range(4):
        call()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = call()
    graph.replay()
    exact(outputs, oracle(data, bits, group_size, True))
    saved = tuple(value.clone() for value in outputs)
    saved_expected = tuple(value.clone() for value in saved)
    other = torch.cuda.Stream()
    other.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(other):
        data[0].bitwise_xor_(1)
        data[1].mul_(.75)
        graph.replay()
        changed = tuple(value.clone() for value in outputs)
    torch.cuda.current_stream().wait_stream(other)
    exact(changed, oracle(data, bits, group_size, True))
    exact(saved, saved_expected)
    torch.cuda.synchronize()
    graph.reset()


@pytest.mark.gpu
@pytest.mark.parametrize('group_size', [32, 64])
@torch.no_grad()
def test_split_hidden_workspace_limit_and_release(group_size):
    for rows, groups in ((128, 1024), (128, 1025), (129, 1024)):
        data = operands(rows, groups, 4, group_size)
        expected = oracle(data, 4, group_size, False)
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        result = actual(data, 4, group_size, False)
        torch.cuda.synchronize()
        peak_extra = torch.cuda.max_memory_allocated() - before
        assert peak_extra <= 32 * 1024**2 + 64 * 1024
        exact(result, expected)
        del result
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated() == before
        del expected, data


@pytest.mark.gpu
@pytest.mark.parametrize('group_size', [32, 64])
@pytest.mark.parametrize('bits', [4, 8])
@torch.no_grad()
def test_split_hidden_preserves_rank128_fallback(bits, group_size):
    data = operands(17, 38, bits, group_size, rank=128)
    exact(actual(data, bits, group_size, True, rank=128),
          oracle(data, bits, group_size, True, rank=128))


@pytest.mark.gpu
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason='requires two CUDA devices')
@pytest.mark.parametrize('group_size', [32, 64])
@torch.no_grad()
def test_split_hidden_current_device_and_per_device_stream(group_size):
    previous_device = torch.cuda.current_device()
    with torch.cuda.device(1):
        data = operands(17, 38, 4, group_size)
        expected = oracle(data, 4, group_size, True)
        previous_stream = torch.cuda.current_stream()
        stream = torch.cuda.Stream()
        stream.wait_stream(previous_stream)
        torch.cuda.set_stream(stream)
    torch.cuda.set_device(0)
    try:
        result = actual(data, 4, group_size, True)
        assert torch.cuda.current_device() == 0
        assert all(value.device == torch.device('cuda:1') for value in result)
        exact(result, expected)
    finally:
        with torch.cuda.device(1):
            stream.synchronize()
            torch.cuda.set_stream(previous_stream)
        torch.cuda.set_device(previous_device)
