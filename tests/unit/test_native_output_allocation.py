"""Full-write and lifetime obligations for native CUDA output allocations."""
import pytest
import torch

from twinquant.kernels.runtime import fused_output, grouped_gemm, lowrank_hidden, pack_codes, quantize_pack
from twinquant.training.quantization.reference import symmetric_quant_reference
from tests.helpers import integer_operands as operands, integer_oracle as oracle, unpack_integer as unpack

pytestmark = pytest.mark.gpu


@pytest.fixture(autouse=True)
def deterministic_policy():
    enabled = torch.are_deterministic_algorithms_enabled()
    warn = torch.is_deterministic_algorithms_warn_only_enabled()
    fill = torch.utils.deterministic.fill_uninitialized_memory
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = True
    try:
        yield
        assert torch.are_deterministic_algorithms_enabled()
        assert torch.utils.deterministic.fill_uninitialized_memory
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn)
        torch.utils.deterministic.fill_uninitialized_memory = fill


@pytest.mark.parametrize('gs', [32, 64])
@pytest.mark.parametrize('bits', [4, 8])
@pytest.mark.parametrize('shape', [(1,1), (3,65), (17,1057), (65,129)])
def test_native_outputs_write_tails(gs, bits, shape):
    m, k = shape
    x, xs, w, ws = operands(m, 71, k, bits, gs)
    qx, qw = [pack_codes(t, bits, group_size=gs).cuda() for t in (x, w)]
    expected = oracle(x, xs, w, ws, gs)
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        actual = grouped_gemm(qx, xs.cuda(), qw, ws.cuda(), bits=bits,
            group_size=gs, n=71, k=k, output_dtype=dtype)
        assert torch.equal(actual.cpu(), expected.to(dtype))
        floating = x.to(device='cuda', dtype=dtype) / 7
        q, s = quantize_pack(floating, bits=bits, group_size=gs)
        reference = symmetric_quant_reference(floating, bits=bits, group_size=gs, block_size=1)
        assert torch.equal(s, reference.scales)
        assert torch.equal(unpack(q,bits,k),reference.codes.reshape(m,k))
        padded = unpack(q,bits,((k+gs-1)//gs)*gs)
        assert torch.count_nonzero(padded[:,k:]) == 0


@pytest.mark.parametrize('gs,rank', [(32,32), (32,64), (32,96), (32,128), (32,192),
                                    (64,64), (64,128), (64,192)])
@pytest.mark.parametrize('bits', [4,8])
def test_hidden_rank_outputs_are_completely_written(gs, rank, bits):
    m, k = 33, 1057
    x, xs, b, bs = operands(m, rank, k, bits, gs)
    xq, bq = [pack_codes(t,bits,group_size=gs).cuda() for t in (x,b)]
    xs, bs = xs.cuda(), bs.cuda()
    for native,dtype in ((False,torch.float32),(True,torch.float16),(True,torch.bfloat16)):
        hidden = grouped_gemm(xq,xs,bq,bs,bits=bits,n=rank,k=k,
            group_size=gs,output_dtype=dtype).half()
        expected = quantize_pack(hidden,bits=bits,group_size=gs)
        actual = lowrank_hidden(xq,xs,bq,bs,bits=bits,k=k,rank=rank,group_size=gs,
            native_casts=native,input_dtype=dtype)
        assert all(torch.equal(a,b) for a,b in zip(actual,expected,strict=True))


@pytest.mark.parametrize('gs', [32,64])
@pytest.mark.parametrize('bits', [4,8])
def test_empty_rows_need_no_output_initialization(gs, bits):
    k,n,rank = 65,73,64
    groups = (k+gs-1)//gs
    qtype = torch.uint8 if bits==4 else torch.int8
    x = torch.empty(0,groups*gs*bits//8,device='cuda',dtype=qtype)
    xs = torch.empty(0,groups,device='cuda',dtype=torch.float16)
    w = torch.zeros(n,x.shape[1],device='cuda',dtype=qtype)
    ws = torch.ones(n,groups,device='cuda',dtype=torch.float16)
    b = torch.zeros(rank,x.shape[1],device='cuda',dtype=qtype)
    bs = torch.ones(rank,groups,device='cuda',dtype=torch.float16)
    h, hs = lowrank_hidden(x,xs,b,bs,bits=bits,k=k,rank=rank,group_size=gs)
    assert h.shape==(0,rank*bits//8) and hs.shape==(0,rank//gs)
    a = torch.zeros(n,rank*bits//8,device='cuda',dtype=qtype)
    ass = torch.ones(n,rank//gs,device='cuda',dtype=torch.float16)
    for dtype in (torch.float32,torch.float16,torch.bfloat16):
        ordinary = grouped_gemm(x,xs,w,ws,bits=bits,n=n,k=k,group_size=gs,output_dtype=dtype)
        fused = fused_output(x,xs,h,hs,w,ws,a,ass,bits=bits,n=n,k=k,rank=rank,
            group_size=gs,output_dtype=dtype)
        assert ordinary.shape==fused.shape==(0,n)
        assert ordinary.dtype==fused.dtype==dtype


@pytest.mark.parametrize('gs', [32,64])
@pytest.mark.parametrize('bits', [4,8])
def test_hidden_nonfinite_scale_boundaries(gs, bits):
    x, xs, w, ws = operands(3,64,65,bits,gs)
    xs[0].zero_(); xs[1,0]=float('nan'); ws[0,0]=float('inf')
    xq,wq = [pack_codes(v,bits,group_size=gs).cuda() for v in (x,w)]
    xs,ws = xs.cuda(),ws.cuda()
    for native,dtype in ((False,torch.float32),(True,torch.bfloat16)):
        reference = quantize_pack(grouped_gemm(xq,xs,wq,ws,bits=bits,n=64,k=65,
            group_size=gs,output_dtype=dtype).half(),bits=bits,group_size=gs)
        actual = lowrank_hidden(xq,xs,wq,ws,bits=bits,k=65,group_size=gs,
            native_casts=native,input_dtype=dtype)
        for a,b in zip(actual,reference,strict=True):
            assert torch.equal(a.view(torch.uint8),b.view(torch.uint8))


@pytest.mark.parametrize('gs', [32,64])
@pytest.mark.parametrize('bits', [4,8])
@torch.no_grad()
def test_fully_written_outputs_survive_graph_and_stream_switch(gs, bits):
    m,k,n,rank = 17,65,73,128
    x = torch.randn(m,k,device='cuda',dtype=torch.bfloat16)
    eq,es = quantize_pack(torch.randn(n,k,device='cuda',dtype=x.dtype),bits=bits,group_size=gs)
    bq,bs = quantize_pack(torch.randn(rank,k,device='cuda',dtype=x.dtype),bits=bits,group_size=gs)
    aq,ass = quantize_pack(torch.randn(n,rank,device='cuda',dtype=x.dtype),bits=bits,group_size=gs)
    def call():
        q,s = quantize_pack(x,bits=bits,group_size=gs)
        h,hs = lowrank_hidden(q,s,bq,bs,bits=bits,k=k,rank=rank,group_size=gs,
            native_casts=True,input_dtype=x.dtype)
        out = fused_output(q,s,h,hs,eq,es,aq,ass,bits=bits,n=n,k=k,rank=rank,
            output_dtype=x.dtype,native_casts=True,group_size=gs)
        return q,s,h,hs,out
    before = call()
    stream = torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):call()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):captured=call()
    graph.replay()
    saved = tuple(t.clone() for t in captured)
    other = torch.cuda.Stream();other.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(other):
        x.normal_();expected=call();graph.replay()
    torch.cuda.current_stream().wait_stream(other)
    assert all(torch.equal(a,b) for a,b in zip(captured,expected,strict=True))
    assert all(torch.equal(a,b) for a,b in zip(saved,before,strict=True))
    torch.cuda.synchronize();graph.reset()
