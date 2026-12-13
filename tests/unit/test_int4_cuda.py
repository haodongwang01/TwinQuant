"""Independent GS32/GS64 integer arithmetic and fused boundary validation."""

import pytest
import torch

from tests.helpers import integer_operands as operands, integer_oracle as oracle, unpack_integer as unpack

from twinquant.kernels.runtime import (
    fused_output, grouped_gemm, lowrank_hidden, pack_codes, quantize_pack,
)
from twinquant.training.quantization.reference import symmetric_quant_reference




@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("k", [1, 31, 32, 33, 63, 64, 65, 127, 128, 129])
@pytest.mark.parametrize("group_size", [32, 64])
def test_signed_packing_and_padding(bits, k, group_size):
    limit = 1 << (bits - 1)
    codes = (torch.arange(3 * k).reshape(3, k) % (2 * limit) - limit).to(torch.int8)
    packed = pack_codes(codes, bits=bits, group_size=group_size)
    padded = unpack(packed, bits, ((k + group_size - 1) // group_size) * group_size)
    assert torch.equal(padded[:, :k], codes)
    assert torch.count_nonzero(padded[:, k:]) == 0






@pytest.mark.gpu
@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("group_size", [32, 64])
def test_quantizer_matches_existing_reference(bits, dtype, group_size):
    torch.manual_seed(42)
    x = torch.randn(3, 7, 65, device="cuda", dtype=dtype)
    x[0, 0] = 0
    limit = (1 << (bits - 1)) - 1
    x[1, 1, :8] = torch.tensor([limit, .5, 1.5, 2.5, -1.5, -2.5, 0, -limit], device=x.device, dtype=dtype)
    smooth = torch.rand(65, device="cuda", dtype=torch.float32) + .5
    for scale in (None, smooth):
        ref_input = x if scale is None else (x.float() / scale).to(dtype)
        reference = symmetric_quant_reference(ref_input, bits=bits, group_size=group_size, block_size=1)
        q, s = quantize_pack(x, bits=bits, smoothing=scale, group_size=group_size)
        assert torch.equal(s, reference.scales)
        assert torch.equal(unpack(q, bits, 65), reference.codes.reshape(-1, 65))


@pytest.mark.gpu
@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("shape", [(1, 1, 1), (3, 17, 31), (7, 35, 33), (17, 65, 65),
                                  (65, 71, 256), (19, 33, 257), (7, 65, 1057)])
@pytest.mark.parametrize("group_size", [32, 64])
def test_integer_gemm_oracle_and_tile_invariance(bits, shape, group_size):
    m, n, k = shape
    x, xs, w, ws = operands(m, n, k, bits, group_size)
    expected = oracle(x, xs, w, ws, group_size)
    args = [pack_codes(x, bits, group_size=group_size).cuda(), xs.cuda(), pack_codes(w, bits, group_size=group_size).cuda(), ws.cuda()]
    for tm in (16, 32, 64):
        actual = grouped_gemm(*args, bits=bits, group_size=group_size, n=n, k=k, output_dtype=torch.float32, tile_m=tm)
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
    one = torch.cat([grouped_gemm(args[0][i:i + 1], args[1][i:i + 1], *args[2:],
                                 bits=bits, group_size=group_size, n=n, k=k, output_dtype=torch.float32) for i in range(m)])
    assert torch.equal(one, actual)


@pytest.mark.gpu
@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("native,dtype", [(False, torch.float16), (True, torch.float16), (True, torch.bfloat16)])
@pytest.mark.parametrize("group_size", [32, 64])
def test_fused_branches_preserve_integer_cast_boundaries(bits, native, dtype, group_size):
    m, n, k, rank = 17, 73, 65, 64
    x, xs, e, es = operands(m, n, k, bits, group_size)
    _, _, b, bs = operands(m, rank, k, bits, group_size)
    _, _, a, ass = operands(m, n, rank, bits, group_size)
    xq, eq, bq, aq = [pack_codes(t, bits, group_size=group_size).cuda() for t in (x, e, b, a)]
    xs, es, bs, ass = [t.cuda() for t in (xs, es, bs, ass)]
    h = grouped_gemm(xq, xs, bq, bs, bits=bits, group_size=group_size, n=rank, k=k,
                     output_dtype=dtype if native else torch.float32).half()
    hq, hs = quantize_pack(h, bits=bits, group_size=group_size)
    fq, fs = lowrank_hidden(xq, xs, bq, bs, bits=bits, k=k, rank=rank, group_size=group_size,
                           native_casts=native, input_dtype=dtype)
    assert torch.equal(hq, fq)
    assert torch.equal(hs, fs)
    low = grouped_gemm(hq, hs, aq, ass, bits=bits, group_size=group_size, n=n, k=rank,
                       output_dtype=torch.float16 if native else torch.float32)
    residual = grouped_gemm(xq, xs, eq, es, bits=bits, group_size=group_size, n=n, k=k,
                            output_dtype=dtype if native else torch.float32)
    expected = ((low.to(dtype) if native else low) + residual).to(dtype)
    actual = fused_output(xq, xs, hq, hs, eq, es, aq, ass, bits=bits, group_size=group_size, n=n, k=k,
                          rank=rank, output_dtype=dtype, native_casts=native)
    assert torch.equal(actual, expected)
    bias = torch.linspace(-.97321, 1.07329, n, device="cuda", dtype=torch.float32)
    total = (low.to(dtype) if native else low) + residual
    expected_bias = ((total.to(dtype) + bias.to(dtype)) if native else total + bias).to(dtype)
    actual_bias = fused_output(xq, xs, hq, hs, eq, es, aq, ass, bits=bits, group_size=group_size, n=n, k=k,
                               rank=rank, output_dtype=dtype, native_casts=native, bias=bias)
    assert torch.equal(actual_bias, expected_bias)


@pytest.mark.gpu
@pytest.mark.parametrize("group_size", [32, 64])
def test_native_ops_capture_reuses_new_inputs(group_size):
    x = torch.randn(7, 65, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(73, 65, device="cuda", dtype=torch.bfloat16)
    wq, ws = quantize_pack(w, group_size=group_size)
    def call():
        xq, xs = quantize_pack(x, group_size=group_size)
        return grouped_gemm(xq, xs, wq, ws, bits=4, group_size=group_size, n=73, k=65, output_dtype=x.dtype)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            call()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        result = call()
    x.normal_()
    expected = call()
    graph.replay()
    assert torch.equal(result, expected)
