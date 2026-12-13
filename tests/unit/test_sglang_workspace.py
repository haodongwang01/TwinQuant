"""Preallocated integer/fusion results, scratch lifetime and graph replay."""
import pytest
import torch

from twinquant.kernels.workspace import IntegerWorkspace, workspace_scope, operator_role
from tests.sglang_helpers import projection


@pytest.mark.gpu
@pytest.mark.parametrize('group,bits,dtype',[(g,b,d) for g in (32,64) for b in (4,8) for d in (torch.float16,torch.bfloat16)])
def test_integer_buffers_preserve_outputs_without_capture_allocation(group,bits,dtype):
    torch.manual_seed(1018)
    module=projection(group,bits,dtype,'cuda')
    x=torch.randn(8,258,device='cuda',dtype=dtype)[:,::2]
    workspace=IntegerWorkspace()
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.inference_mode(),torch.cuda.stream(stream):
        expected=module(x)
        with workspace_scope(workspace):
            actual=module(x)
            assert torch.equal(expected,actual)
            workspace.freeze();prepared=workspace.preparations
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=stream):actual=module(x)
        graph.replay()
        assert torch.equal(expected,actual)
        x.mul_(.7);expected=module(x)
        graph.replay()
        assert torch.equal(expected,actual)
        assert workspace.preparations==prepared and workspace.nbytes<512*1024**2
        with workspace_scope(workspace),pytest.raises(RuntimeError,match='Unprepared'):
            module(x[:4])
    torch.cuda.current_stream().wait_stream(stream)


@pytest.mark.gpu
@pytest.mark.parametrize('group',[32,64])
@pytest.mark.parametrize('candidate',['qkv','shared'])
def test_fused_buffers_do_not_alias_live_sibling_outputs(group,candidate):
    from twinquant.integrations.sglang.shared_projection import JointQKV,SharedProjection
    torch.manual_seed(1019)
    modules=[projection(group,4,torch.bfloat16,'cuda') for _ in range(3)]
    x=torch.randn(4,129,device='cuda',dtype=torch.bfloat16)
    operation=JointQKV(modules) if candidate=='qkv' else SharedProjection(modules[:2])
    workspace=IntegerWorkspace();stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    def tensors(value):return value if isinstance(value,tuple) else (value,)
    with torch.inference_mode(),torch.cuda.stream(stream):
        expected=operation(x)
        with workspace_scope(workspace):
            actual=operation(x)
            assert all(torch.equal(a,b) for a,b in zip(tensors(actual),tensors(expected)))
            workspace.freeze();prepared=workspace.preparations
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=stream):actual=operation(x)
        graph.replay()
        assert all(torch.equal(a,b) for a,b in zip(tensors(actual),tensors(expected)))
        x.mul_(.85);expected=operation(x);graph.replay()
        assert all(torch.equal(a,b) for a,b in zip(tensors(actual),tensors(expected)))
        assert workspace.preparations==prepared
    torch.cuda.current_stream().wait_stream(stream)


@pytest.mark.gpu
def test_buffered_hidden_partials_and_stream_ownership():
    from twinquant.kernels.runtime import quantize_pack,lowrank_hidden,pack_codes
    torch.manual_seed(1020)
    x=torch.randn(8,4096,device='cuda',dtype=torch.bfloat16)
    w=pack_codes(torch.randint(-3,4,(64,4096),device='cuda',dtype=torch.int8))
    scales=torch.full((64,128),.02,device='cuda',dtype=torch.float16)
    def operation():
        q,s=quantize_pack(x)
        return lowrank_hidden(q,s,w,scales,bits=4,k=4096,native_casts=True,input_dtype=x.dtype)
    with torch.inference_mode():
        expected=operation();workspace=IntegerWorkspace();streams=[torch.cuda.Stream(),torch.cuda.Stream()];outputs=[]
        for stream in streams:
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream),workspace_scope(workspace):outputs.append(operation())
        for stream in streams:torch.cuda.current_stream().wait_stream(stream)
        assert all(torch.equal(a,b) for output in outputs for a,b in zip(output,expected))
        assert outputs[0][0].data_ptr()!=outputs[1][0].data_ptr()
        assert any(len(buffers)>=3 for buffers in workspace.entries.values())


def test_workspace_scope_restores_on_failure():
    from twinquant.kernels.workspace import _active,_role
    assert _active.get() is None
    with pytest.raises(ValueError):
        with workspace_scope(IntegerWorkspace()),operator_role('probe'):
            raise ValueError('probe')
    assert _active.get() is None and _role.get()=='shared_input'
