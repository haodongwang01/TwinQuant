"""Bit-exact parity tests for GS64 fused RMSNorm/quantize, JointQKV, and 8B/32B adaptive GEMM."""
import pytest
import torch

from twinquant.integrations.sglang.projection import StageAIntegerLinear
from twinquant.integrations.sglang.shared_projection import JointQKV
from twinquant.kernels.row_norm import rms_norm_quantize, row_norm
from twinquant.kernels.runtime import (
    fused_output,
    grouped_gemm,
    lowrank_hidden,
    pack_codes,
    quantize_pack,
)
from twinquant.kernels.workspace import IntegerWorkspace, operator_role, workspace_scope

pytestmark = pytest.mark.gpu


def _skip_if_no_sm80():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("Requires SM80+ CUDA GPU")


@pytest.mark.parametrize("group_size", [32, 64])
@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("width", [129, 4096, 5120])
@pytest.mark.parametrize("with_smooth", [False, True])
@torch.inference_mode()
def test_rms_norm_quantize_gs32_gs64_bit_exact_and_graph(group_size, bits, dtype, width, with_smooth):
    _skip_if_no_sm80()
    torch.manual_seed(20261209)
    for rows in (1, 3, 8, 33):
        x = (torch.randn(rows, width, device="cuda", dtype=dtype) * 1.7).contiguous()
        w = (torch.randn(width, device="cuda", dtype=dtype) * 0.5 + 1.0).contiguous()
        smooth = torch.linspace(0.75, 1.35, width, device="cuda", dtype=torch.float32) if with_smooth else None

        normed = row_norm(x, w, 1e-6)
        exp_q, exp_s = quantize_pack(normed, bits=bits, smoothing=smooth, group_size=group_size)
        act_q, act_s = rms_norm_quantize(x, w, 1e-6, bits=bits, smoothing=smooth, group_size=group_size)
        assert torch.equal(act_q, exp_q)
        assert torch.equal(act_s.view(torch.int16), exp_s.view(torch.int16))

    # Verify IntegerWorkspace buffered CUDA Graph capture & replay
    x = torch.randn(4, width, device="cuda", dtype=dtype)
    w = (torch.randn(width, device="cuda", dtype=dtype) * 0.5 + 1.0).contiguous()
    smooth = torch.linspace(0.8, 1.2, width, device="cuda", dtype=torch.float32) if with_smooth else None
    ws = IntegerWorkspace()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), workspace_scope(ws), operator_role("test.norm_quant"):
        rms_norm_quantize(x, w, 1e-6, bits=bits, smoothing=smooth, group_size=group_size)
    ws.freeze()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        with workspace_scope(ws), operator_role("test.norm_quant"):
            gq, gs = rms_norm_quantize(x, w, 1e-6, bits=bits, smoothing=smooth, group_size=group_size)
    x.mul_(0.85).add_(0.1)
    graph.replay()
    torch.cuda.current_stream().wait_stream(stream)
    exp_q, exp_s = quantize_pack(row_norm(x, w, 1e-6), bits=bits, smoothing=smooth, group_size=group_size)
    assert torch.equal(gq, exp_q)
    assert torch.equal(gs.view(torch.int16), exp_s.view(torch.int16))
    graph.reset()


@pytest.mark.parametrize(
    "k,n,bits",
    [
        (4096, 1024, 4),
        (4096, 4096, 4),
        (4096, 12288, 4),
        (12288, 4096, 8),
        (5120, 1024, 4),
        (5120, 8192, 4),
        (8192, 5120, 4),
        (5120, 25600, 4),
        (25600, 5120, 8),
    ],
)
@torch.inference_mode()
def test_gs64_8b_and_32b_shapes_match_reference_oracle(k, n, bits):
    _skip_if_no_sm80()
    torch.manual_seed(90832)
    rank = 64
    groups = k // 64
    limit = 1 << (bits - 1)
    e_codes = torch.randint(-limit, limit, (n, k), device="cuda", dtype=torch.int8)
    b_codes = torch.randint(-limit, limit, (rank, k), device="cuda", dtype=torch.int8)
    a_codes = torch.randint(-limit, limit, (n, rank), device="cuda", dtype=torch.int8)
    eq = pack_codes(e_codes, bits, group_size=64)
    bq = pack_codes(b_codes, bits, group_size=64)
    aq = pack_codes(a_codes, bits, group_size=64)
    es = (torch.rand(n, groups, device="cuda") * 0.02 + 0.001).half()
    bs = (torch.rand(rank, groups, device="cuda") * 0.02 + 0.001).half()
    a_scales = (torch.rand(n, 1, device="cuda") * 0.02 + 0.001).half()

    for rows in (1, 2, 3, 4, 6, 8, 12, 16, 32, 64, 129, 257, 512):
        x = torch.randn(rows, k, device="cuda", dtype=torch.bfloat16)
        xq, xs = quantize_pack(x, bits=bits, group_size=64)
        hq, hs = lowrank_hidden(
            xq, xs, bq, bs, bits=bits, k=k, rank=rank,
            native_casts=True, input_dtype=torch.bfloat16, group_size=64,
        )
        ref_hidden = grouped_gemm(
            xq, xs, bq, bs, bits=bits, n=rank, k=k,
            output_dtype=torch.bfloat16, tile_m=-32, group_size=64,
        ).half()
        ref_hq, ref_hs = quantize_pack(ref_hidden, bits=bits, group_size=64)
        assert torch.equal(hq, ref_hq), (k, n, bits, rows)
        assert torch.equal(hs.view(torch.int16), ref_hs.view(torch.int16)), (k, n, bits, rows)

        out = fused_output(
            xq, xs, hq, hs, eq, es, aq, a_scales,
            bits=bits, n=n, k=k, rank=rank,
            output_dtype=torch.bfloat16, native_casts=True, group_size=64,
        )
        ref_out = fused_output(
            xq, xs, ref_hq, ref_hs, eq, es, aq, a_scales,
            bits=bits, n=n, k=k, rank=rank,
            output_dtype=torch.bfloat16, native_casts=True, tile_m=-32, group_size=64,
        )
        assert torch.equal(out, ref_out), (k, n, bits, rows)
        del x, xq, xs, hq, hs, ref_hidden, ref_hq, ref_hs, out, ref_out


@pytest.mark.parametrize("k,widths", [(4096, (4096, 1024, 1024)), (5120, (8192, 1024, 1024))])
@torch.inference_mode()
def test_joint_qkv_gs64_8b_and_32b_geometries_exact(k, widths):
    _skip_if_no_sm80()
    torch.manual_seed(3208)
    smooth = torch.linspace(0.85, 1.15, k, device="cuda", dtype=torch.float32)
    modules = []
    for n in widths:
        parts = {}
        for name, (r, c) in {"rtl2": (64, k), "l1r": (n, 64), "e": (n, k)}.items():
            codes = torch.randint(-7, 7, (r, c), device="cuda", dtype=torch.int8)
            parts[name] = (
                pack_codes(codes, 4, group_size=64),
                (torch.rand(r, c // 64, device="cuda") * 0.02 + 0.001).half(),
            )
        modules.append(
            StageAIntegerLinear(
                k, n, 64, bits=4, group_size=64, numerical_mode="qwen",
                parts=parts, smoothing=smooth, bias=None,
            )
        )
    joint = JointQKV(modules, max_joint_rows=4)
    assert joint.joint_eligible
    for rows in (1, 2, 3, 4, 8):
        x = torch.randn(rows, k, device="cuda", dtype=torch.bfloat16)
        expected = tuple(m(x) for m in modules)
        actual = joint(x)
        assert all(torch.equal(a, b) for a, b in zip(actual, expected, strict=True)), (k, rows)
