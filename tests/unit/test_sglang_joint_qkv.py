"""Joint submission versus independent integer branches, including unequal GQA widths."""
import pytest
import torch
from twinquant.integrations.sglang.projection import StageAIntegerLinear
from twinquant.integrations.sglang.shared_projection import JointQKV
from twinquant.kernels.runtime import pack_codes


def make_projection(group,bits,dtype,n,device):
    parts={}
    for name,(rows,columns) in {'rtl2':(64,129),'l1r':(n,64),'e':(n,129)}.items():
        codes=torch.randint(-3,4,(rows,columns),dtype=torch.int8,device=device)
        parts[name]=(pack_codes(codes,bits,group_size=group),
            torch.rand(rows,(columns+group-1)//group,device=device,dtype=torch.float16)*.03)
    return StageAIntegerLinear(129,n,64,bits=bits,group_size=group,
        numerical_mode='qwen' if dtype==torch.bfloat16 else 'packed',parts=parts,
        smoothing=torch.linspace(.8,1.2,129,device=device),bias=torch.randn(n,device=device)*.03)


@pytest.mark.gpu
@pytest.mark.parametrize('group,dtype',[(32,torch.float16),(32,torch.bfloat16),(64,torch.float16),(64,torch.bfloat16)])
def test_joint_qkv_matches_distinct_branches_tail_bias_and_streams(group,dtype):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()<(8,0):pytest.skip('SM80+')
    torch.manual_seed(1111)
    modules=[make_projection(group,4,dtype,n,'cuda') for n in (65,33,17)]
    operation=JointQKV(modules)
    original=[m.e_qweight.data_ptr() for m in modules]
    with torch.inference_mode():
        for rows in (1,2,3,4,8,16,32,33,1024):
            x=torch.randn(rows,260,device='cuda',dtype=dtype)[:,1:259:2]
            expected=tuple(m(x) for m in modules);actual=operation(x)
            assert all(torch.equal(a,b) for a,b in zip(expected,actual,strict=True)),rows
        assert operation.joint_calls==7
        x=torch.randn(4,129,device='cuda',dtype=dtype)
        expected=tuple(m(x) for m in modules);outputs=[]
        streams=[torch.cuda.Stream(),torch.cuda.Stream()]
        for stream in streams:
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):outputs.append(operation(x))
        for stream in streams:torch.cuda.current_stream().wait_stream(stream)
        assert all(torch.equal(a,b) for values in outputs for a,b in zip(expected,values,strict=True))
    assert original==[m.e_qweight.data_ptr() for m in modules]


def test_mixed_bits_keep_shared_input_fallback_without_joint_build():
    modules=[make_projection(32,b,torch.bfloat16,n,'cpu') for b,n in [(4,65),(8,33),(4,17)]]
    operation=JointQKV(modules)
    assert not operation.joint_eligible
    assert [g.indices for g in operation.groups]==[(0,2),(1,)]
