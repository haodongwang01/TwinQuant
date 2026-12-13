"""Integrated hidden batching, mutation fallbacks and transient ownership."""
import gc
import io
import pickle
import weakref
from contextlib import nullcontext

import pytest
import torch
from torch import nn

from tests.helpers import sibling_native as native, sibling_parent as parent_model
from twinquant.inference.shared_inputs import InputProof, input_scope, shared_quantized_input, shared_hidden_input
from twinquant.inference.sibling_hidden import BUFFER_NAMES, HiddenProof, prepare_hidden_inputs, clear_hidden_inputs
from twinquant.inference.sibling_modules import install_shared_inputs
from twinquant.kernels import runtime


def siblings(*, count=3, group_size=32, bits=4, dtype=torch.float16,
             mode='packed', device='cuda', k=1057):
    parent = nn.Module().eval()
    for index, n in enumerate((73, 65, 128)[:count]):
        parent.add_module(f'branch{index}', native(k, n, device=device, dtype=dtype,
            mode=mode, bits=bits, group_size=group_size,
            smoothing=torch.ones(k, device=device), seed=31+index))
    return parent


def prepare(parent, **options):
    modules = tuple(parent.children())
    parent._twinquant_input_proof = InputProof.build(modules)
    parent._twinquant_hidden_proof = prepare_hidden_inputs(parent, modules, **options)
    return parent._twinquant_hidden_proof


def call(parent, x, *, independent=False):
    with input_scope(None if independent else parent._twinquant_input_proof,
                     None if independent else parent._twinquant_hidden_proof):
        return tuple(module(x) for module in parent.children())


def exact(actual, expected):
    assert len(actual) == len(expected)
    for a, b in zip(actual, expected, strict=True):
        assert a.shape == b.shape and a.dtype == b.dtype
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


def test_cpu_preparation_is_inactive_and_does_not_change_state():
    parent = siblings(device='cpu')
    before = set(parent.state_dict())
    assert prepare(parent) is None
    assert set(parent.state_dict()) == before
    assert not any(name in parent._buffers for name in BUFFER_NAMES)


def test_reserved_buffer_collision_and_cleanup_preserve_user_buffer():
    parent = siblings(device='cpu')
    value = torch.ones(1)
    parent.register_buffer(BUFFER_NAMES[0],value)
    assert prepare(parent) is None
    clear_hidden_inputs(parent)
    assert parent._buffers[BUFFER_NAMES[0]] is value


def test_transient_proof_pickle_restores_inactive_and_weak_parent():
    parent = siblings(device='cpu')
    modules = tuple(parent.children())
    derived = (torch.cat([m.rtl2_qweight for m in modules]),
               torch.cat([m.rtl2_scales for m in modules]))
    proof = HiddenProof(parent, modules, derived, sum(t.numel()*t.element_size() for t in derived))
    restored = pickle.loads(pickle.dumps(proof))
    assert restored.accepts(modules[0]) is None
    ref = weakref.ref(parent)
    del parent
    gc.collect()
    assert ref() is None
    assert proof.accepts(modules[0]) is None


def test_hidden_proof_pins_source_and_derived_storage_until_release():
    parent = siblings(device='cpu')
    modules = tuple(parent.children())
    derived = (torch.cat([m.rtl2_qweight for m in modules]),
               torch.cat([m.rtl2_scales for m in modules]))
    for name, value in zip(BUFFER_NAMES, derived):
        parent.register_buffer(name, value, persistent=False)
    proof = HiddenProof(parent, modules, derived, sum(t.numel()*t.element_size() for t in derived))
    assert proof.accepts(modules[0]) is not None
    pointers = modules[0].rtl2_qweight.data_ptr(), derived[0].data_ptr()
    owners = weakref.ref(proof.storage_owners[0]), weakref.ref(proof.storage_owners[-2])
    modules[0].rtl2_qweight.data = modules[0].rtl2_qweight.clone()
    derived[0].data = derived[0].clone()
    assert proof.accepts(modules[0]) is None
    assert tuple(owner().data_ptr() for owner in owners) == pointers
    del proof
    gc.collect()
    assert all(owner() is None for owner in owners)


def test_hidden_proof_rejects_duplicate_member_indices():
    parent = siblings(device='cpu')
    module = parent.branch0
    derived = torch.cat([module.rtl2_qweight]*2), torch.cat([module.rtl2_scales]*2)
    with pytest.raises(ValueError,match='distinct sibling'):
        HiddenProof(parent,(module,module),derived,0)


@pytest.mark.gpu
@pytest.mark.parametrize('group_size', [32, 64])
@pytest.mark.parametrize('bits', [4, 8])
@pytest.mark.parametrize('dtype,mode', [(torch.float16,'packed'), (torch.float16,'qwen'), (torch.bfloat16,'qwen')])
@pytest.mark.parametrize('count', [2, 3])
@torch.no_grad()
def test_combined_hidden_and_full_outputs_are_bit_exact(group_size, bits, dtype, mode, count):
    parent = siblings(count=count, group_size=group_size, bits=bits, dtype=dtype, mode=mode)
    state_keys = set(parent.state_dict())
    proof = prepare(parent)
    assert proof is not None
    assert set(parent.state_dict()) == state_keys
    assert all(name in parent._non_persistent_buffers_set for name in BUFFER_NAMES)
    assert proof.nbytes == sum(t.numel()*t.element_size() for t in proof.derived)
    x = torch.randn(129, 1057, device='cuda', dtype=dtype)
    expected = call(parent, x, independent=True)
    with input_scope(parent._twinquant_input_proof, proof):
        for module in parent.children():
            quantized = shared_quantized_input(module, x)
            actual = shared_hidden_input(module, x, quantized)
            reference = runtime.lowrank_hidden(*quantized, module.rtl2_qweight, module.rtl2_scales,
                bits=bits, k=1057, rank=64, native_casts=mode=='qwen', input_dtype=dtype, group_size=group_size)
            exact(actual, reference)
    exact(call(parent, x), expected)


@pytest.mark.gpu
@pytest.mark.parametrize('group_size', [32, 64])
@pytest.mark.parametrize('rows', [128, 129])
@torch.no_grad()
def test_hidden_call_count_and_small_row_fallback(monkeypatch, group_size, rows):
    parent = siblings(group_size=group_size)
    assert prepare(parent) is not None
    x = torch.randn(1, rows, 1057, device='cuda', dtype=torch.float16)
    expected = call(parent, x, independent=True)
    ranks = []
    original = runtime.lowrank_hidden

    def tracked(*args, **kwargs):
        ranks.append(kwargs['rank'])
        return original(*args, **kwargs)

    monkeypatch.setattr(runtime, 'lowrank_hidden', tracked)
    exact(call(parent, x), expected)
    assert ranks == ([192] if rows > 128 else [64, 64, 64])


@pytest.mark.gpu
@pytest.mark.parametrize('group_size', [32, 64])
@pytest.mark.parametrize('bits', [4, 8])
@pytest.mark.parametrize('mode', ['packed', 'qwen'])
@torch.no_grad()
def test_combined_nonfinite_and_subnormal_scales(group_size, bits, mode):
    parent = siblings(group_size=group_size, bits=bits, dtype=torch.bfloat16, mode=mode)
    for module in parent.children():
        module.rtl2_scales[0, 0] = float('nan')
        module.rtl2_scales[1, 0] = float('inf')
        module.rtl2_scales[2, 1] = -float('inf')
        module.rtl2_scales[3, 1] = 0.
        module.rtl2_scales[4, 2] = torch.ones((), device='cuda', dtype=torch.int16).view(torch.float16)
    assert prepare(parent) is not None
    x = torch.randn(129, 1057, device='cuda', dtype=torch.bfloat16)
    exact(call(parent, x), call(parent, x, independent=True))


@pytest.mark.gpu
@pytest.mark.parametrize('group_size', [32, 64])
@pytest.mark.parametrize('mutation', ['source_inplace','source_storage','source_replace','scale',
    'mode','derived_inplace','derived_storage','derived_replace','derived_stride','smoothing','child'])
@torch.no_grad()
def test_each_child_revalidates_after_combined_result_exists(group_size, mutation):
    parent = siblings(group_size=group_size, dtype=torch.bfloat16, mode='qwen')
    assert prepare(parent) is not None
    x = torch.randn(129, 1057, device='cuda', dtype=torch.bfloat16)
    with input_scope(parent._twinquant_input_proof, parent._twinquant_hidden_proof):
        first = parent.branch0(x)
        if mutation == 'source_inplace':
            parent.branch1.rtl2_qweight.bitwise_xor_(1)
        elif mutation == 'source_storage':
            parent.branch1.rtl2_qweight.data = parent.branch1.rtl2_qweight.clone()
        elif mutation == 'source_replace':
            parent.branch1.rtl2_qweight = parent.branch1.rtl2_qweight.clone()
        elif mutation == 'scale':
            parent.branch1.rtl2_scales.mul_(.75)
        elif mutation == 'mode':
            parent.branch1.numerical_mode = 'packed'
        elif mutation == 'derived_inplace':
            parent._buffers[BUFFER_NAMES[0]].bitwise_xor_(1)
        elif mutation == 'derived_storage':
            parent._buffers[BUFFER_NAMES[0]].data = parent._buffers[BUFFER_NAMES[0]].clone()
        elif mutation == 'derived_replace':
            parent._buffers[BUFFER_NAMES[0]] = parent._buffers[BUFFER_NAMES[0]].clone()
        elif mutation == 'derived_stride':
            parent._buffers[BUFFER_NAMES[1]].transpose_(0, 1)
        elif mutation == 'smoothing':
            parent.branch1.smoothing.mul_(.75)
        else:
            parent.branch1 = native(1057, 65, device='cuda', dtype=torch.bfloat16,
                                   group_size=group_size, mode='qwen', seed=119)
        later = parent.branch1(x), parent.branch2(x)
    reference = call(parent, x, independent=True)
    exact((first,), reference[:1])
    exact(later, reference[1:])


@pytest.mark.gpu
@pytest.mark.parametrize('group_size', [32, 64])
@pytest.mark.parametrize('mutation', ['inplace','storage','different'])
@torch.no_grad()
def test_new_input_discards_scoped_hidden_outputs(group_size, mutation):
    parent = siblings(group_size=group_size)
    assert prepare(parent) is not None
    x = torch.randn(129, 1057, device='cuda', dtype=torch.float16)
    with input_scope(parent._twinquant_input_proof, parent._twinquant_hidden_proof):
        first = parent.branch0(x)
        saved = first.clone()
        if mutation == 'inplace':
            x.mul_(.75)
        elif mutation == 'storage':
            x.data = torch.randn_like(x)
        else:
            x = torch.randn_like(x)
        later = parent.branch1(x), parent.branch2(x)
    exact(later, call(parent, x, independent=True)[1:])
    exact((first,), (saved,))


@pytest.mark.gpu
@pytest.mark.parametrize('group_size', [32,64])
@torch.no_grad()
def test_hidden_cache_nested_exception_and_stream_ownership(group_size):
    parent = siblings(group_size=group_size)
    proof = prepare(parent)
    assert proof is not None
    x = torch.randn(129,1057,device='cuda',dtype=torch.float16)
    other_input = torch.randn_like(x)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with input_scope(parent._twinquant_input_proof, proof):
        quantized = shared_quantized_input(parent.branch0,x)
        first = shared_hidden_input(parent.branch0,x,quantized)
        saved = tuple(t.clone() for t in first)
        with pytest.raises(RuntimeError,match='nested failure'):
            with input_scope(parent._twinquant_input_proof, proof):
                other_quantized = shared_quantized_input(parent.branch0,other_input)
                assert shared_hidden_input(parent.branch0,other_input,other_quantized) is not first
                raise RuntimeError('nested failure')
        assert shared_hidden_input(parent.branch0,x,quantized) is first
        with torch.cuda.stream(stream):
            different_stream_quantized = shared_quantized_input(parent.branch0,x)
            different_stream_hidden = shared_hidden_input(parent.branch0,x,different_stream_quantized)
            assert different_stream_hidden is not first
        torch.cuda.current_stream().wait_stream(stream)
        exact(first,saved)
        exact(different_stream_hidden,first)
    with input_scope(parent._twinquant_input_proof, proof):
        later_quantized = shared_quantized_input(parent.branch0,x)
        assert shared_hidden_input(parent.branch0,x,later_quantized) is not first
    torch.cuda.synchronize()


@pytest.mark.gpu
@pytest.mark.parametrize('group_size', [32,64])
@torch.no_grad()
def test_data_rebinding_cannot_reuse_proved_gpu_storage(group_size):
    parent = siblings(group_size=group_size)
    proof = prepare(parent)
    assert proof is not None
    smooth_pointer = parent.branch1.smoothing.data_ptr()
    weight_pointer = parent.branch1.rtl2_qweight.data_ptr()
    derived_pointer = proof.derived[0].data_ptr()
    for _ in range(16):
        parent.branch1.smoothing.data = torch.full_like(parent.branch1.smoothing,2.)
        parent.branch1.rtl2_qweight.data = torch.full_like(parent.branch1.rtl2_qweight,3)
        proof.derived[0].data = torch.full_like(proof.derived[0],4)
        assert parent.branch1.smoothing.data_ptr()!=smooth_pointer
        assert parent.branch1.rtl2_qweight.data_ptr()!=weight_pointer
        assert proof.derived[0].data_ptr()!=derived_pointer
        assert not parent._twinquant_input_proof.accepts(parent.branch1)
        assert proof.accepts(parent.branch1) is None
    x = torch.randn(129,1057,device='cuda',dtype=torch.float16)
    exact(call(parent,x),call(parent,x,independent=True))


@pytest.mark.gpu
@pytest.mark.parametrize('family', ['qwen3','llama'])
@pytest.mark.parametrize('kind', ['attention','mlp'])
@torch.no_grad()
def test_real_parent_weight_hook_preserves_call_order(family, kind):
    model = parent_model(family, kind, device='cuda', dtype=torch.bfloat16)
    assert install_shared_inputs(model) == 1
    parent = model.parent
    assert parent._twinquant_hidden_proof is not None
    x = torch.randn(1, 129, 128, device='cuda', dtype=torch.bfloat16)
    if kind == 'mlp':
        operation = lambda: parent(x)
        child = parent.up_proj
    else:
        position = torch.ones(1,129,32,device='cuda',dtype=x.dtype), torch.zeros(1,129,32,device='cuda',dtype=x.dtype)
        operation = lambda: parent(x, position_embeddings=position, attention_mask=None)
        child = parent.k_proj
    def mutate(module, args):
        module.rtl2_scales.mul_(.75)
    hook = child.register_forward_pre_hook(mutate)
    actual = operation()
    hook.remove()
    parent._twinquant_input_proof = None
    expected = operation()
    exact((actual[0] if isinstance(actual,tuple) else actual,),
          (expected[0] if isinstance(expected,tuple) else expected,))


@pytest.mark.gpu
@torch.no_grad()
def test_tied_gate_up_module_preserves_independent_hidden_calls():
    model = parent_model('llama','mlp',device='cuda',dtype=torch.float16)
    model.parent.up_proj = model.parent.gate_proj
    x = torch.randn(1,129,128,device='cuda',dtype=torch.float16)
    expected = model.parent(x)
    assert install_shared_inputs(model) == 1
    assert model.parent._twinquant_hidden_proof is None
    exact((model.parent(x),),(expected,))


@pytest.mark.gpu
@pytest.mark.parametrize('group_size', [32,64])
@pytest.mark.parametrize('mutation', ['source','derived','derived_replace','input'])
@torch.no_grad()
def test_exact_graph_replays_new_inputs_and_recaptures_hidden_state(group_size, mutation):
    from twinquant.evaluation.graph import ExactGraph
    parent = siblings(group_size=group_size)
    assert prepare(parent) is not None
    operation = lambda x: torch.cat(call(parent,x),dim=-1)
    graph = ExactGraph(parent,operation,input_ndim=2,min_calls=1,headroom_bytes=0,
                       max_bytes=512*1024**2,capture_context=nullcontext)
    x = torch.randn(129,1057,device='cuda',dtype=torch.float16)
    try:
        graph(x)
        saved = graph(x)
        saved_copy = saved.clone()
        changed = torch.randn_like(x)
        exact((graph(changed),),(operation(changed),))
        exact((saved,),(saved_copy,))
        if mutation == 'source':
            parent.branch1.rtl2_qweight.bitwise_xor_(1)
        elif mutation == 'derived':
            parent._buffers[BUFFER_NAMES[0]].bitwise_xor_(1)
        elif mutation == 'derived_replace':
            parent._buffers[BUFFER_NAMES[1]] = parent._buffers[BUFFER_NAMES[1]].clone()
        else:
            changed.mul_(.75)
        exact((graph(changed),),(operation(changed),))
        if mutation != 'input':
            assert graph.stats()['invalidations'] == 1
            exact((graph(x),),(operation(x),))
            assert graph.stats()['captures'] >= 2
    finally:
        graph.clear()


@pytest.mark.gpu
@torch.no_grad()
def test_preparation_budget_and_low_memory_leave_no_derived_buffers(monkeypatch):
    parent = siblings()
    values = [value for module in parent.children() for value in (module.rtl2_qweight,module.rtl2_scales)]
    nbytes = sum(value.numel()*value.element_size() for value in values)
    assert prepare(parent,max_bytes=nbytes-1) is None
    assert not any(name in parent._buffers for name in BUFFER_NAMES)
    monkeypatch.setattr(torch.cuda,'mem_get_info',lambda device=None:(0,1024**3))
    assert prepare(parent) is None
    assert not any(name in parent._buffers for name in BUFFER_NAMES)


@pytest.mark.gpu
@torch.no_grad()
def test_negative_scale_view_uses_independent_preparation_fallback():
    parent = siblings()
    parent.branch1.rtl2_scales = torch._neg_view(parent.branch1.rtl2_scales)
    assert prepare(parent) is None
    assert not any(name in parent._buffers for name in BUFFER_NAMES)


@pytest.mark.gpu
@torch.no_grad()
def test_actual_installed_parent_pickle_and_apply_release_proof():
    model = parent_model('llama','mlp',device='cuda',dtype=torch.float16)
    original_keys = set(model.state_dict())
    assert install_shared_inputs(model) == 1
    assert set(model.state_dict()) == original_keys
    x = torch.randn(1,129,128,device='cuda',dtype=torch.float16)
    expected = model.parent(x)
    payload = io.BytesIO()
    torch.save(model,payload)
    payload.seek(0)
    restored = torch.load(payload,weights_only=False)
    assert restored.parent._twinquant_hidden_proof.parent is None
    exact((restored.parent(x),),(expected,))
    refs = [weakref.ref(t) for t in model.parent._twinquant_hidden_proof.derived]
    model.to(dtype=torch.bfloat16)
    gc.collect()
    assert model.parent._twinquant_hidden_proof is None
    assert not any(name in model.parent._buffers for name in BUFFER_NAMES)
    assert all(ref() is None for ref in refs)
    assert set(model.state_dict()) == original_keys


@pytest.mark.gpu
@pytest.mark.skipif(torch.cuda.device_count()<2,reason='requires two CUDA devices')
@pytest.mark.parametrize('group_size',[32,64])
@torch.no_grad()
def test_hidden_scope_uses_tensor_device_and_its_current_stream(group_size):
    original_device = torch.cuda.current_device()
    with torch.cuda.device(1):
        parent = siblings(group_size=group_size,device='cuda:1')
        assert prepare(parent) is not None
        x = torch.randn(129,1057,device='cuda:1',dtype=torch.float16)
        expected = call(parent,x,independent=True)
        original_stream = torch.cuda.current_stream()
        stream = torch.cuda.Stream()
        stream.wait_stream(original_stream)
        torch.cuda.set_stream(stream)
    torch.cuda.set_device(0)
    try:
        actual = call(parent,x)
        assert torch.cuda.current_device()==0
        assert all(value.device==torch.device('cuda:1') for value in actual)
        exact(actual,expected)
    finally:
        with torch.cuda.device(1):
            stream.synchronize()
            torch.cuda.set_stream(original_stream)
        torch.cuda.set_device(original_device)
