import pytest
import torch
from twinquant.integrations.sglang.shared_projection import SharedProjection
from tests.sglang_helpers import projection


def test_sharing_contract_and_original_weight_ownership():
    a,b,c=[projection(32,4,torch.bfloat16,'cpu') for _ in range(3)]
    group=SharedProjection([a,b,c])
    assert [g.indices for g in group.groups]==[(0,1,2)]
    assert group.modules[0].e_qweight.data_ptr()==a.e_qweight.data_ptr()
    c.smoothing[0]+=1
    group=SharedProjection([a,b,c])
    assert [g.indices for g in group.groups]==[(0,1),(2,)]
    d=projection(64,4,torch.bfloat16,'cpu')
    e=projection(32,8,torch.bfloat16,'cpu')
    assert len(SharedProjection([a,d,e]).groups)==3


@pytest.mark.gpu
@pytest.mark.parametrize('group,bits,dtype',[(g,b,d) for g in (32,64) for b in (4,8) for d in (torch.float16,torch.bfloat16)])
def test_shared_quantization_preserves_full_projection_and_streams(group,bits,dtype,monkeypatch):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()<(8,0):pytest.skip('SM80+')
    torch.manual_seed(27)
    modules=[projection(group,bits,dtype,'cuda') for _ in range(3)]
    shared=SharedProjection(modules)
    before=[tuple(t.data_ptr() for t in m.buffers()) for m in modules]
    with torch.inference_mode():
        for rows in (1,2,4,8,16,32,1024):
            x=torch.randn(rows,260,device='cuda',dtype=dtype)[:,1:259:2]
            expected=tuple(m(x) for m in modules)
            actual=shared(x)
            assert all(torch.equal(a,b) for a,b in zip(expected,actual,strict=True))
        monkeypatch.setattr('twinquant.integrations.sglang.shared_projection.scratch_rows',lambda *args:3)
        x=torch.randn(17,129,device='cuda',dtype=dtype)
        expected=tuple(m(x) for m in modules)
        streams=[torch.cuda.Stream(),torch.cuda.Stream()];results=[]
        for stream in streams:
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream): results.append(shared(x))
        for stream in streams:torch.cuda.current_stream().wait_stream(stream)
        assert all(torch.equal(a,b) for actual in results for a,b in zip(expected,actual,strict=True))
    assert before==[tuple(t.data_ptr() for t in m.buffers()) for m in modules]
    assert shared.saved_quantizations==2*shared.shared_quantizations


def test_candidate_dispatch_requires_actual_eligible_rows():
    from twinquant.integrations.sglang.shared_projection import projection_scope,qkv_candidate_eligible
    from twinquant.integrations.sglang.metadata import BatchMetadata
    assert not qkv_candidate_eligible(1024)
    for lengths,eligible in [((1024,),True),((512,512),False),((1023,1),False)]:
        with projection_scope(BatchMetadata('prefill',1024,1024,lengths,eligible,'test')):
            assert qkv_candidate_eligible(1024)==eligible
    with projection_scope(BatchMetadata('decode',3,4,(1,1,1),False,'test')):
        assert not qkv_candidate_eligible(4)
    with projection_scope(BatchMetadata('decode',4,4,(1,)*4,False,'test')):
        assert qkv_candidate_eligible(4)
    assert not qkv_candidate_eligible(4)
