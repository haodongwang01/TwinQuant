"""Exact owning split copies, including raw FP16 payloads and capture lifetime."""
import pytest
import torch

from twinquant.kernels.runtime import _split_hidden


def inputs(rows, bits, group_size, siblings, offset=0, device='cuda'):
    width=64*bits//8
    count=rows*siblings*width
    raw=((torch.arange(count+offset,device=device,dtype=torch.int64)*37+19)&255)
    packed=raw.to(torch.uint8 if bits==4 else torch.int8)[offset:].reshape(rows,siblings*width)
    count=rows*siblings*(64//group_size)
    raw=(torch.arange(count+1,device=device,dtype=torch.int64)*17+31).to(torch.int16)
    scales=raw.view(torch.float16)[1:].reshape(rows,siblings*(64//group_size))
    return packed,scales


def reference(packed, scales, siblings):
    return tuple((q.clone(memory_format=torch.contiguous_format),
                  s.clone(memory_format=torch.contiguous_format)) for q,s in
                 zip(packed.chunk(siblings,dim=1),scales.chunk(siblings,dim=1),strict=True))


def exact(actual, expected):
    assert len(actual)==len(expected)
    for pair,other in zip(actual,expected,strict=True):
        for left,right in zip(pair,other,strict=True):
            assert left.shape==right.shape and left.dtype==right.dtype and left.is_contiguous()
            assert left.storage_offset()==0
            assert torch.equal(left.view(torch.uint8),right.view(torch.uint8))


@pytest.fixture(autouse=True)
def preserve_deterministic_policy():
    enabled=torch.are_deterministic_algorithms_enabled()
    warn=torch.is_deterministic_algorithms_warn_only_enabled()
    fill=torch.utils.deterministic.fill_uninitialized_memory
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory=True
    try:
        yield
        assert torch.are_deterministic_algorithms_enabled()
        assert torch.utils.deterministic.fill_uninitialized_memory
    finally:
        torch.use_deterministic_algorithms(enabled,warn_only=warn)
        torch.utils.deterministic.fill_uninitialized_memory=fill


def test_split_requires_cuda_before_loading_extension():
    packed=torch.empty(2,64,dtype=torch.uint8)
    scales=torch.empty(2,4,dtype=torch.float16)
    with pytest.raises(ValueError,match='CUDA'):
        _split_hidden(packed,scales,siblings=2,bits=4,group_size=32)


@pytest.mark.gpu
@pytest.mark.parametrize('rows',[0,1,17,129,257,3840])
@pytest.mark.parametrize('bits',[4,8])
@pytest.mark.parametrize('group_size',[32,64])
@pytest.mark.parametrize('siblings',[2,3])
@pytest.mark.parametrize('offset',[0,1])
@torch.no_grad()
def test_split_copies_every_bit_and_owns_outputs(rows,bits,group_size,siblings,offset):
    packed,scales=inputs(rows,bits,group_size,siblings,offset)
    expected=reference(packed,scales,siblings)
    actual=_split_hidden(packed,scales,siblings=siblings,bits=bits,group_size=group_size)
    exact(actual,expected)
    if rows:
        addresses=[t.data_ptr() for pair in actual for t in pair]
        assert len(set(addresses))==2*siblings
        assert packed.data_ptr() not in addresses and scales.data_ptr() not in addresses
        packed.zero_()
        scales.zero_()
        exact(actual,expected)


@pytest.mark.gpu
@pytest.mark.parametrize('group_size',[32,64])
@torch.no_grad()
def test_split_preserves_all_fp16_bit_patterns(group_size):
    siblings,bits=2,4
    rows=65536//(siblings*(64//group_size))
    packed,scales=inputs(rows,bits,group_size,siblings,3)
    scales.view(torch.int16).copy_(torch.arange(65536,device='cuda').to(torch.int16).reshape_as(scales))
    actual=_split_hidden(packed,scales,siblings=siblings,bits=bits,group_size=group_size)
    exact(actual,reference(packed,scales,siblings))


@pytest.mark.gpu
@pytest.mark.parametrize('bits',[4,8])
@pytest.mark.parametrize('group_size',[32,64])
@pytest.mark.parametrize('siblings',[2,3])
@torch.no_grad()
def test_split_graph_changed_input_and_lifetime(bits,group_size,siblings):
    packed,scales=inputs(129,bits,group_size,siblings,1)
    def call():
        return _split_hidden(packed,scales,siblings=siblings,bits=bits,group_size=group_size)
    initial=call()
    initial_expected=reference(packed,scales,siblings)
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(4):
            call()
    torch.cuda.current_stream().wait_stream(stream)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):
        output=call()
    graph.replay()
    exact(output,initial_expected)
    saved=tuple(tuple(t.clone() for t in pair) for pair in output)
    other=torch.cuda.Stream()
    other.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(other):
        packed.bitwise_xor_(53)
        scales.view(torch.int16).bitwise_xor_(719)
        expected=reference(packed,scales,siblings)
        graph.replay()
    torch.cuda.current_stream().wait_stream(other)
    exact(output,expected)
    exact(saved,initial_expected)
    exact(initial,initial_expected)
    torch.cuda.synchronize()
    graph.reset()


@pytest.mark.gpu
@pytest.mark.parametrize('kind',['siblings','bits','packed_dtype','scale_dtype','packed_shape',
    'scale_shape','packed_noncontiguous','scale_noncontiguous','packed_negative','scale_negative','scale_grad','scale_cpu'])
def test_split_rejects_unsupported_storage(kind):
    packed,scales=inputs(129,4,32,2)
    siblings,bits=2,4
    if kind=='siblings': siblings=4
    elif kind=='bits': bits=3
    elif kind=='packed_dtype': packed=packed.to(torch.int8)
    elif kind=='scale_dtype': scales=scales.float()
    elif kind=='packed_shape': packed=packed[:,:32].contiguous()
    elif kind=='scale_shape': scales=scales[:128]
    elif kind=='packed_noncontiguous': packed=packed.T.contiguous().T
    elif kind=='scale_noncontiguous': scales=scales.T.contiguous().T
    elif kind=='packed_negative': packed=torch._neg_view(packed)
    elif kind=='scale_negative': scales=torch._neg_view(scales)
    elif kind=='scale_grad': scales.requires_grad_(True)
    elif kind=='scale_cpu': scales=scales.cpu()
    with pytest.raises(RuntimeError):
        _split_hidden(packed,scales,siblings=siblings,bits=bits,group_size=32)


@pytest.mark.gpu
@pytest.mark.skipif(torch.cuda.device_count()<2,reason='requires two CUDA devices')
@pytest.mark.parametrize('group_size',[32,64])
@torch.no_grad()
def test_split_restores_device_and_uses_input_device_stream(group_size):
    with torch.cuda.device(0):
        packed,scales=inputs(129,8,group_size,3,1,device='cuda:1')
        stream=torch.cuda.Stream(device=1)
        stream.wait_stream(torch.cuda.current_stream(1))
        with torch.cuda.stream(stream),torch.cuda.device(0):
            actual=_split_hidden(packed,scales,siblings=3,bits=8,group_size=group_size)
            assert torch.cuda.current_device()==0
        torch.cuda.current_stream(1).wait_stream(stream)
        exact(actual,reference(packed,scales,3))
        assert all(t.device==torch.device('cuda:1') for pair in actual for t in pair)
        with pytest.raises(RuntimeError,match='one CUDA device'):
            _split_hidden(packed,scales.to('cuda:0'),siblings=3,bits=8,group_size=group_size)
        torch.cuda.synchronize(1)
