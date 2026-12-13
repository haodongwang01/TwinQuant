"""Per-parent quantization sharing, proof invalidation, and actual CUDA outputs."""
import copy
import gc
from contextlib import nullcontext
from concurrent.futures import ThreadPoolExecutor
import io
import weakref
from threading import Barrier, Lock
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from tests.helpers import sibling_native as native, sibling_parent as parent_model

from twinquant.inference.linear import NativeInt4Linear
from twinquant.inference.shared_inputs import InputProof, input_scope, shared_quantized_input
from twinquant.kernels import runtime


def simple_members(count=3, smoothing=True):
    modules = []
    for _ in range(count):
        module = nn.Module()
        module.in_features, module.weight_bits, module.group_size = 65, 4, 32
        module.register_buffer('smoothing', torch.ones(65) if smoothing else None)
        modules.append(module.eval())
    return modules


@pytest.fixture
def fake_quantizer(monkeypatch):
    calls = []
    lock = Lock()

    def quantize(value, **options):
        result = value.clone(), torch.ones(1)
        with lock:
            calls.append((value, options, result))
        return result

    monkeypatch.setattr(runtime, 'quantize_pack', quantize)
    return calls


@pytest.mark.parametrize('smoothing', [False, True])
def test_shares_only_within_one_scope(fake_quantizer, smoothing):
    members = simple_members(smoothing=smoothing)
    proof = InputProof.build(members)
    x = torch.randn(3, 65)
    assert shared_quantized_input(members[0], x) is None
    with input_scope(proof):
        values = [shared_quantized_input(m, x) for m in members]
        assert values[0] is values[1] is values[2]
    assert shared_quantized_input(members[0], x) is None
    with input_scope(proof):
        assert shared_quantized_input(members[0], x) is not values[0]
    assert len(fake_quantizer) == 2


@pytest.mark.parametrize('change', ['inplace', 'storage', 'different', 'view', 'transpose'])
def test_changed_input_cannot_reuse_codes(fake_quantizer, change):
    members = simple_members()
    x = torch.randn(65, 65)
    with input_scope(InputProof.build(members)):
        old = shared_quantized_input(members[0], x)
        if change == 'inplace':
            x.mul_(.75)
        elif change == 'storage':
            x.data = x.clone()
        elif change == 'different':
            x = x.clone()
        elif change == 'view':
            x = x.view_as(x)
        else:
            x.transpose_(0, 1)
        new = shared_quantized_input(members[1], x)
        assert old is not new
        assert torch.equal(new[0], x)
    assert len(fake_quantizer) == 2


@pytest.mark.parametrize('change', ['inplace', 'storage', 'replace', 'none', 'width', 'bits', 'group'])
def test_smoothing_and_contract_changes_invalidate_member(fake_quantizer, change):
    members = simple_members()
    proof = InputProof.build(members)
    x = torch.randn(3, 65)
    with input_scope(proof):
        old = shared_quantized_input(members[0], x)
        if change == 'inplace':
            members[1].smoothing.mul_(.75)
        elif change == 'storage':
            members[1].smoothing.data = members[1].smoothing.clone()
        elif change == 'replace':
            members[1].smoothing = members[1].smoothing.clone()
        elif change == 'none':
            members[1].smoothing = None
        elif change == 'width':
            members[1].in_features = 64
        elif change == 'bits':
            members[1].weight_bits = 8
        else:
            members[1].group_size = 64
        assert shared_quantized_input(members[1], x) is None
        assert shared_quantized_input(members[2], x) is old
    assert len(fake_quantizer) == 1


def test_proof_keeps_original_storage_alive_across_data_rebinding():
    members = simple_members()
    proof = InputProof.build(members)
    pointer = members[1].smoothing.data_ptr()
    owner = weakref.ref(proof.storage_owners[1])
    members[1].smoothing.data = torch.full_like(members[1].smoothing, 2.)
    members[1].smoothing.data = torch.full_like(members[1].smoothing, 3.)
    assert proof.storage_owners[1].data_ptr() == pointer
    assert torch.equal(proof.storage_owners[1], torch.ones(65))
    assert not proof.accepts(members[1])
    del proof
    gc.collect()
    assert owner() is None


def test_scoped_input_storage_pin_is_released_on_new_input(fake_quantizer):
    from twinquant.inference.shared_inputs import _current
    members = simple_members()
    x = torch.randn(3, 65)
    pointer = x.data_ptr()
    with input_scope(InputProof.build(members)):
        first = shared_quantized_input(members[0], x)
        scope = _current.get()
        owner = weakref.ref(scope.cached[4])
        x.data = torch.full_like(x, 2.)
        x.data = torch.full_like(x, 3.)
        assert scope.cached[4].data_ptr() == pointer
        second = shared_quantized_input(members[1], x)
        assert second is not first
        assert torch.equal(second[0], x)
        assert owner() is None


@pytest.mark.parametrize('kind', ['inference', 'requires_grad', 'sparse', 'meta', 'subclass'])
def test_unsupported_input_never_enters_cache(fake_quantizer, kind):
    members = simple_members()
    if kind == 'inference':
        with torch.inference_mode():
            x = torch.randn(3, 65)
    elif kind == 'requires_grad':
        x = torch.randn(3, 65, requires_grad=True)
    elif kind == 'sparse':
        x = torch.randn(3, 65).to_sparse()
    elif kind == 'subclass':
        class CustomTensor(torch.Tensor):
            pass
        x = torch.randn(3, 65).as_subclass(CustomTensor)
    else:
        x = torch.empty(3, 65, device='meta')
    with input_scope(InputProof.build(members)):
        assert shared_quantized_input(members[0], x) is None
    assert not fake_quantizer


@pytest.mark.parametrize('change', ['different_values', 'mixed_none', 'different_contract', 'training', 'unversioned'])
def test_installation_proof_rejects_mismatches(change):
    members = simple_members()
    if change == 'different_values':
        members[1].smoothing[0] = 2
    elif change == 'mixed_none':
        members[1].smoothing = None
    elif change == 'different_contract':
        members[1].group_size = 64
    elif change == 'training':
        members[1].train()
    else:
        with torch.inference_mode():
            members[1].smoothing = torch.ones(65)
    assert InputProof.build(members) is None


def test_nested_exception_restores_outer_scope(fake_quantizer):
    members = simple_members()
    proof = InputProof.build(members)
    x = torch.randn(3, 65)
    with input_scope(proof):
        original = shared_quantized_input(members[0], x)
        with pytest.raises(ValueError, match='expected'):
            with input_scope(proof):
                assert shared_quantized_input(members[1], x) is not original
                raise ValueError('expected')
        with input_scope(None):
            assert shared_quantized_input(members[1], x) is None
        assert shared_quantized_input(members[2], x) is original
    assert shared_quantized_input(members[0], x) is None
    assert len(fake_quantizer) == 2


def test_smoothing_proof_compares_bits_including_signed_zero_and_nan():
    members = simple_members()
    for member in members:
        member.smoothing[0] = 0.
    members[1].smoothing[0] = -0.
    assert torch.equal(members[0].smoothing, members[1].smoothing)
    assert InputProof.build(members) is None
    for member in members:
        member.smoothing[0] = float('nan')
    assert not torch.equal(members[0].smoothing, members[1].smoothing)
    assert InputProof.build(members) is not None


@pytest.mark.parametrize('kind', ['dtype', 'shape', 'stride', 'negative_view'])
def test_smoothing_proof_rejects_unsupported_storage(kind):
    members = simple_members()
    if kind == 'dtype':
        members[1].smoothing = members[1].smoothing.half()
    elif kind == 'shape':
        members[1].smoothing = members[1].smoothing.view(1, -1)
    elif kind == 'stride':
        members[1].smoothing = torch.ones(130)[::2]
    else:
        members[1].smoothing = torch._neg_view(members[1].smoothing)
    assert InputProof.build(members) is None


def test_concurrent_threads_own_independent_scopes(fake_quantizer):
    members = simple_members()
    proof = InputProof.build(members)
    x = torch.randn(3, 65)
    barrier = Barrier(2)

    def call():
        with input_scope(proof):
            first = shared_quantized_input(members[0], x)
            barrier.wait(timeout=15)
            assert shared_quantized_input(members[1], x) is first
            return first

    with ThreadPoolExecutor(max_workers=2) as executor:
        left, right = list(executor.map(lambda _: call(), range(2)))
    assert left is not right
    assert len(fake_quantizer) == 2




@pytest.mark.parametrize('family', ['qwen3', 'llama'])
@pytest.mark.parametrize('kind', ['attention', 'mlp'])
def test_installed_parents_preserve_state_children_and_serialization(family, kind):
    from twinquant.inference.sibling_modules import install_shared_inputs
    model = parent_model(family, kind)
    keys = list(model.state_dict())
    children = tuple(id(x) for x in model.parent.children())
    state = {key: value.clone() for key, value in model.state_dict().items()}
    assert install_shared_inputs(model) == 1
    assert install_shared_inputs(model) == 0
    assert list(model.state_dict()) == keys
    assert tuple(id(x) for x in model.parent.children()) == children
    buffer = io.BytesIO()
    torch.save(model, buffer)
    buffer.seek(0)
    for restored in (copy.deepcopy(model), torch.load(buffer, weights_only=False)):
        assert list(restored.state_dict()) == keys
        assert all(torch.equal(restored.state_dict()[key], value) for key, value in state.items())
        # Serialized pointer/version proofs cannot authorize new tensor storage.
        proof = restored.parent._twinquant_input_proof
        for member, _, _, _ in proof.members.values():
            assert proof.members.get(id(member)) is None


def test_proof_keeps_original_smoothing_identity_alive():
    members = simple_members()
    proof = InputProof.build(members)
    original = weakref.ref(members[1].smoothing)
    members[1].smoothing = None
    gc.collect()
    assert original() is not None
    members[1].smoothing = torch.ones(65)
    assert not proof.accepts(members[1])
    del proof
    gc.collect()
    assert original() is None


def test_parent_apply_releases_stale_installation_proof():
    from twinquant.inference.sibling_modules import install_shared_inputs
    model = parent_model()
    for module in (model.parent.gate_proj, model.parent.up_proj):
        module.smoothing = torch.ones(128)
    assert install_shared_inputs(model) == 1
    proof = weakref.ref(model.parent._twinquant_input_proof)
    keys = list(model.state_dict())
    model.to(dtype=torch.bfloat16)
    gc.collect()
    assert model.parent._twinquant_input_proof is None
    assert proof() is None
    assert list(model.state_dict()) == keys
    assert model.parent.gate_proj.smoothing.dtype == torch.float32


@pytest.mark.parametrize('change', ['family', 'training', 'override', 'values', 'child_type'])
def test_installation_respects_explicit_unsupported_parent(change):
    from twinquant.inference.sibling_modules import install_shared_inputs
    model = parent_model()
    if change == 'family':
        model.config.model_type = 'unsupported'
    elif change == 'training':
        model.train()
    elif change == 'override':
        model.parent.forward = lambda x: x
    elif change == 'values':
        model.parent.up_proj.smoothing = torch.ones(128)
    else:
        model.parent.up_proj = nn.Linear(128, 192)
    assert install_shared_inputs(model) == 0


def test_installed_parent_exception_restores_call_scope(fake_quantizer, monkeypatch):
    from twinquant.inference.llama import MLP
    from twinquant.inference.sibling_modules import install_shared_inputs
    model = parent_model()
    assert install_shared_inputs(model) == 1
    x = torch.randn(1, 3, 128)

    def fail(parent, value):
        assert shared_quantized_input(parent.gate_proj, value) is not None
        raise RuntimeError('parent failure')

    monkeypatch.setattr(MLP, 'forward', fail)
    with pytest.raises(RuntimeError, match='parent failure'):
        model.parent(x)
    assert shared_quantized_input(model.parent.gate_proj, x) is None
    assert len(fake_quantizer) == 1


@pytest.mark.gpu
@pytest.mark.parametrize('group_size', [32, 64])
@pytest.mark.parametrize('bits', [4, 8])
@pytest.mark.parametrize('dtype,mode', [(torch.float16, 'packed'), (torch.float16, 'qwen'), (torch.bfloat16, 'qwen')])
@pytest.mark.parametrize('rows', [1, 17, 129])
@torch.no_grad()
def test_shared_cuda_branches_are_exact(group_size, bits, dtype, mode, rows):
    torch.manual_seed(19)
    smoothing = torch.rand(1057, device='cuda')+.5
    modules = [native(1057, n, bits=bits, group_size=group_size, dtype=dtype, mode=mode,
                      device='cuda', smoothing=smoothing.clone(), seed=31+i)
               for i, n in enumerate((73, 65, 128))]
    x = torch.randn(rows, 1057, device='cuda', dtype=dtype)
    expected = [module(x) for module in modules]
    with input_scope(InputProof.build(modules)):
        actual = [module(x) for module in modules]
    assert all(torch.equal(a, b) for a, b in zip(actual, expected))


@pytest.mark.gpu
@pytest.mark.parametrize('group_size', [32, 64])
@pytest.mark.parametrize('rows', [1, 16, 64, 127, 128, 129])
@torch.no_grad()
def test_small_rows_skip_signatures_and_preserve_quantization_counts(monkeypatch, group_size, rows):
    from twinquant.inference import shared_inputs

    modules = [native(1057, n, device='cuda', group_size=group_size,
                      smoothing=torch.ones(1057, device='cuda'), seed=29+i)
               for i, n in enumerate((73, 65, 128))]
    proof = InputProof.build(modules)
    assert proof is not None
    x = torch.randn(1, rows, 1057, device='cuda', dtype=torch.float16)
    expected = [module(x) for module in modules]
    quantizations, signatures = [], []
    original_quantize, original_signature = runtime.quantize_pack, shared_inputs._signature

    def quantize(*args, **kwargs):
        quantizations.append(1)
        return original_quantize(*args, **kwargs)

    def signature(value):
        signatures.append(1)
        return original_signature(value)

    monkeypatch.setattr(runtime, 'quantize_pack', quantize)
    monkeypatch.setattr(shared_inputs, '_signature', signature)
    with input_scope(proof):
        actual = [module(x) for module in modules]
    assert len(quantizations) == (1 if rows > 128 else 3)
    if rows <= 128:
        assert not signatures
    else:
        assert len(signatures) == 6
    assert all(torch.equal(a.view(torch.int16), b.view(torch.int16))
               for a, b in zip(actual, expected))


@pytest.mark.gpu
@pytest.mark.parametrize('group_size', [32, 64])
@pytest.mark.parametrize('rows', [128, 129])
@torch.no_grad()
def test_shared_cuda_graph_mutation_streams_and_ownership(group_size, rows):
    modules = [native(1057, 73, device='cuda', dtype=torch.bfloat16, mode='qwen',
                      group_size=group_size, smoothing=torch.ones(1057, device='cuda'), seed=i+19)
               for i in range(3)]
    proof = InputProof.build(modules)
    x = torch.randn(rows, 1057, device='cuda', dtype=torch.bfloat16)

    def call():
        with input_scope(proof):
            return tuple(module(x) for module in modules)

    for _ in range(4):
        call()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = call()
    graph.replay()
    saved = tuple(value.clone() for value in output)
    expected_saved = tuple(module(x) for module in modules)
    other = torch.cuda.Stream()
    other.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(other):
        x.mul_(.75)
        graph.replay()
        changed = tuple(value.clone() for value in output)
    torch.cuda.current_stream().wait_stream(other)
    assert all(torch.equal(a, b) for a, b in zip(changed, (m(x) for m in modules)))
    assert all(torch.equal(a, b) for a, b in zip(saved, expected_saved))
    with input_scope(proof):
        first = shared_quantized_input(modules[0], x)
        with torch.cuda.stream(other):
            second = shared_quantized_input(modules[1], x)
        if rows <= 128:
            assert first is second is None
        else:
            assert first is not second
    torch.cuda.current_stream().wait_stream(other)
    torch.cuda.synchronize()
    graph.reset()


@pytest.mark.gpu
@pytest.mark.parametrize('family', ['qwen3', 'llama'])
@pytest.mark.parametrize('kind', ['attention', 'mlp'])
@pytest.mark.parametrize('rows', [128, 129])
@torch.no_grad()
def test_real_parent_calls_share_counts_and_preserve_hook_changes(monkeypatch, family, kind, rows):
    from twinquant.inference.sibling_modules import install_shared_inputs
    model = parent_model(family, kind, device='cuda', dtype=torch.bfloat16)
    x = torch.randn(1, rows, 128, device='cuda', dtype=torch.bfloat16)
    parent = model.parent
    if kind == 'mlp':
        call = lambda: parent(x)
        child = parent.up_proj
        count = 2
    else:
        position = torch.ones(1, rows, 32, device='cuda', dtype=x.dtype), torch.zeros(1, rows, 32, device='cuda', dtype=x.dtype)
        call = lambda: parent(x, position_embeddings=position, attention_mask=None)
        child = parent.k_proj
        count = 3

    def tensor(value):
        return value[0] if isinstance(value, tuple) else value

    expected = tensor(call())
    original = runtime.quantize_pack
    seen = []

    def tracked(*args, **kwargs):
        seen.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(runtime, 'quantize_pack', tracked)
    assert install_shared_inputs(model) == 1
    actual = tensor(call())
    assert len(seen) == (1 if rows > 128 else count)
    assert torch.equal(actual, expected)
    seen.clear()
    hook = child.register_forward_pre_hook(lambda module, args: (args[0]*.75,))
    hooked = tensor(call())
    assert len(seen) >= 2
    proof = parent._twinquant_input_proof
    parent._twinquant_input_proof = None
    expected_hooked = tensor(call())
    assert torch.equal(hooked, expected_hooked)
    hook.remove()
    parent._twinquant_input_proof = proof
    # Original smoothing mutation invalidates only that member's equality proof.
    child.smoothing = torch.ones(128, device='cuda')*1.5
    changed = tensor(call())
    parent._twinquant_input_proof = None
    expected_changed = tensor(call())
    assert torch.equal(changed, expected_changed)


@pytest.mark.gpu
@pytest.mark.parametrize('family', ['qwen3', 'llama'])
@pytest.mark.parametrize('mutation', ['smoothing', 'weight', 'hook', 'child'])
@pytest.mark.parametrize('rows', [128, 129])
@torch.no_grad()
def test_production_graph_recaptures_shared_parent_changes(family, mutation, rows):
    from twinquant.evaluation.graph import ExactGraph
    from twinquant.inference.sibling_modules import install_shared_inputs
    model = parent_model(family, 'mlp', device='cuda', dtype=torch.bfloat16)
    assert install_shared_inputs(model) == 1
    parent = model.parent
    graph = ExactGraph(model, parent, input_ndim=3, min_calls=1, headroom_bytes=0,
                       max_bytes=512*1024**2, capture_context=nullcontext)
    x = torch.randn(1, rows, 128, device='cuda', dtype=torch.bfloat16)
    hook = None
    try:
        graph(x)
        saved = graph(x)
        saved_expected = parent(x)
        assert graph.stats()['captures'] == graph.stats()['replays'] == 1
        changed = torch.randn_like(x)
        assert torch.equal(graph(changed), parent(changed))
        assert torch.equal(saved, saved_expected)
        if mutation == 'smoothing':
            parent.up_proj.smoothing = torch.ones(128, device='cuda')*.75
        elif mutation == 'weight':
            parent.gate_proj.e_qweight.bitwise_xor_(1)
        elif mutation == 'hook':
            hook = parent.up_proj.register_forward_pre_hook(lambda module, args: (args[0]*.75,))
        else:
            parent.up_proj = native(128, 192, device='cuda', dtype=torch.bfloat16,
                                   mode='qwen' if family == 'qwen3' else 'packed', seed=351)
        assert torch.equal(graph(changed), parent(changed))
        assert graph.stats()['invalidations'] == 1
        assert torch.equal(graph(x), parent(x))
        assert graph.stats()['captures'] >= 2
    finally:
        graph.clear()
        if hook is not None:
            hook.remove()


@pytest.mark.gpu
@pytest.mark.parametrize('group_size', [32, 64])
@torch.no_grad()
def test_signed_zero_smoothing_uses_independent_quantization(group_size):
    modules = [native(65, 73, device='cuda', group_size=group_size,
                      smoothing=torch.ones(65, device='cuda'), seed=29+i) for i in range(2)]
    modules[0].smoothing[0], modules[1].smoothing[0] = 0., -0.
    assert InputProof.build(modules) is None
    x = torch.randn(7, 65, device='cuda', dtype=torch.float16)
    expected = [module(x) for module in modules]
    with input_scope(InputProof.build(modules)):
        actual = [module(x) for module in modules]
    # Division by signed zero may produce NaNs; compare their exact payloads too.
    assert all(torch.equal(a.view(torch.int16), b.view(torch.int16))
               for a, b in zip(actual, expected))


@pytest.mark.gpu
@pytest.mark.parametrize('group_size', [32, 64])
def test_inference_tensor_inputs_use_exact_independent_fallback(group_size):
    modules = [native(65, 73, device='cuda', group_size=group_size, seed=29+i) for i in range(2)]
    proof = InputProof.build(modules)
    with torch.inference_mode():
        x = torch.randn(7, 65, device='cuda', dtype=torch.float16)
        expected = [module(x) for module in modules]
        with input_scope(proof):
            assert shared_quantized_input(modules[0], x) is None
            actual = [module(x) for module in modules]
        assert all(torch.equal(a, b) for a, b in zip(actual, expected))


@pytest.mark.gpu
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason='requires two CUDA devices')
@pytest.mark.parametrize('group_size', [32, 64])
@torch.no_grad()
def test_shared_inputs_preserve_current_device_and_per_device_stream(group_size):
    previous_device = torch.cuda.current_device()
    with torch.cuda.device(1):
        modules = [native(1057, 73, device='cuda:1', group_size=group_size, seed=29+i) for i in range(2)]
        proof = InputProof.build(modules)
        x = torch.randn(129, 1057, device='cuda:1', dtype=torch.float16)
        expected = [module(x) for module in modules]
        previous_stream = torch.cuda.current_stream()
        stream = torch.cuda.Stream()
        stream.wait_stream(previous_stream)
        torch.cuda.set_stream(stream)
    torch.cuda.set_device(0)
    try:
        with input_scope(proof):
            actual = [module(x) for module in modules]
        assert torch.cuda.current_device() == 0
        assert all(value.device == torch.device('cuda:1') for value in actual)
        assert all(torch.equal(a, b) for a, b in zip(actual, expected))
    finally:
        with torch.cuda.device(1):
            stream.synchronize()
            torch.cuda.set_stream(previous_stream)
        torch.cuda.set_device(previous_device)
