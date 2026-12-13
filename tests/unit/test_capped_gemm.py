"""Force the capped fused entry and compare its unchanged integer semantics."""
import pytest
import torch

from twinquant.kernels.runtime import fused_output, grouped_gemm, lowrank_hidden, pack_codes, quantize_pack


def operands(rows, columns, k):
    generator = torch.Generator().manual_seed(53613+rows+columns+k)
    values = []
    for count in (rows, columns):
        code = torch.randint(-8, 8, (count,k), dtype=torch.int8, generator=generator)
        code[0,::2], code[0,1::2] = -8, 7
        scale = (torch.rand(count,(k+31)//32,generator=generator)*.01+.001).half()
        values.append((pack_codes(code,4).cuda(),scale.cuda()))
    return (*values[0],*values[1])


def same_bits(left, right):
    dtype = torch.int32 if left.dtype == torch.float32 else torch.int16
    assert torch.equal(left.view(dtype),right.view(dtype))


@pytest.mark.gpu
@pytest.mark.parametrize('dtype,native', [(torch.float32,False),(torch.float16,False),
                                        (torch.float16,True),(torch.bfloat16,True)])
@pytest.mark.parametrize('m', [17,64,257])
@torch.no_grad()
def test_capped_entry_matches_independent_stages_and_uncapped_tile(dtype,native,m):
    n,k,rank = 73,1057,64
    x,xs,e,es = operands(m,n,k)
    _,_,b,bs = operands(m,rank,k)
    _,_,a,ass = operands(m,n,rank)
    hidden = grouped_gemm(x,xs,b,bs,bits=4,n=rank,k=k,
                          output_dtype=dtype if native else torch.float32).half()
    h,hs = quantize_pack(hidden,bits=4)
    low = grouped_gemm(h,hs,a,ass,bits=4,n=n,k=rank,
                       output_dtype=torch.float16 if native else torch.float32)
    residual = grouped_gemm(x,xs,e,es,bits=4,n=n,k=k,
                            output_dtype=dtype if native else torch.float32)
    bias = torch.linspace(-.97321,1.07329,n,device='cuda',dtype=torch.float32)
    total = (low.to(dtype) if native else low)+residual
    expected = ((total.to(dtype)+bias.to(dtype)) if native else total+bias).to(dtype)
    options = dict(bits=4,n=n,k=k,rank=rank,output_dtype=dtype,native_casts=native,bias=bias)
    capped = fused_output(x,xs,h,hs,e,es,a,ass,tile_m=64,**options)
    uncapped = fused_output(x,xs,h,hs,e,es,a,ass,tile_m=32,**options)
    same_bits(capped,expected)
    same_bits(capped,uncapped)


@pytest.mark.gpu
@pytest.mark.parametrize('dtype,native', [(torch.float32,False),(torch.float16,False),
                                        (torch.float16,True),(torch.bfloat16,True)])
@torch.no_grad()
def test_capped_entry_preserves_nonfinite_payloads_against_uncapped(dtype,native):
    m,n,k,rank = 17,73,1057,64
    x,xs,e,es = operands(m,n,k)
    h,hs,a,ass = operands(m,n,rank)
    xs[0,0],xs[1,1],es[0,1] = float('nan'),float('inf'),0.
    es[1,0],es[2,2] = float('inf'),-0.
    options = dict(bits=4,n=n,k=k,rank=rank,output_dtype=dtype,native_casts=native)
    capped = fused_output(x,xs,h,hs,e,es,a,ass,tile_m=64,**options)
    uncapped = fused_output(x,xs,h,hs,e,es,a,ass,tile_m=32,**options)
    same_bits(capped,uncapped)


@pytest.mark.gpu
@pytest.mark.parametrize('dtype,native', [(torch.float16,False),(torch.bfloat16,True)])
@torch.no_grad()
def test_capped_entry_graph_new_input_and_output_ownership(dtype,native):
    m,n,k,rank = 65,73,1057,64
    _,_,e,es = operands(m,n,k)
    _,_,b,bs = operands(m,rank,k)
    _,_,a,ass = operands(m,n,rank)
    x = torch.randn(m,k,device='cuda',dtype=dtype)

    def call():
        xq,xs = quantize_pack(x,bits=4)
        h,hs = lowrank_hidden(xq,xs,b,bs,bits=4,k=k,rank=rank,
                              native_casts=native,input_dtype=dtype)
        return fused_output(xq,xs,h,hs,e,es,a,ass,bits=4,n=n,k=k,rank=rank,
                             output_dtype=dtype,native_casts=native,tile_m=64)

    for _ in range(4):
        call()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = call()
    graph.replay()
    saved,expected_saved = result.clone(),call()
    x.mul_(.75)
    graph.replay()
    same_bits(result,call())
    same_bits(saved,expected_saved)
    torch.cuda.synchronize()
    graph.reset()
