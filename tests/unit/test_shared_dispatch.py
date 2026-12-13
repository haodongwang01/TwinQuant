"""Independent small-row dispatch and exact large-row sharing boundaries."""
import weakref

import pytest
import torch
from torch import nn

from tests.helpers import sibling_native
from twinquant.inference import shared_inputs
from twinquant.inference.sibling_hidden import prepare_hidden_inputs


def test_direct_scope_nested_exception_reentry_and_release():
    proof = object()
    scope = shared_inputs.input_scope(proof)
    with scope:
        owner = shared_inputs._current.get()
        observed = weakref.ref(owner)
        with pytest.raises(RuntimeError, match='already entered'):
            with scope:
                pass
        assert shared_inputs._current.get() is owner
        with pytest.raises(ValueError, match='nested'):
            with shared_inputs.input_scope(None):
                assert shared_inputs._current.get() is None
                raise ValueError('nested')
        assert shared_inputs._current.get() is owner
        del owner
    assert shared_inputs._current.get() is None and observed() is None
    with scope:
        assert shared_inputs._current.get().proof is proof
    assert shared_inputs._current.get() is None


@pytest.mark.gpu
@pytest.mark.parametrize('rows', [1, 128, 129])
@pytest.mark.parametrize('group_size', [32, 64])
@pytest.mark.parametrize('bits', [4, 8])
@pytest.mark.parametrize('dtype,mode', [(torch.float16, 'packed'), (torch.bfloat16, 'qwen')])
@torch.no_grad()
def test_small_rows_bypass_shared_helpers_and_large_rows_use_them(monkeypatch, rows, group_size, bits, dtype, mode):
    modules = [sibling_native(2048, n, bits=bits, group_size=group_size,
               dtype=dtype, mode=mode, device='cuda', seed=41+n) for n in (65, 73)]
    parent = nn.Module().eval()
    for index, module in enumerate(modules):
        parent.add_module(f'branch{index}', module)
    proof = shared_inputs.InputProof.build(modules)
    hidden = prepare_hidden_inputs(parent, modules)
    assert proof is not None and hidden is not None
    x = torch.randn(rows, 2048, device='cuda', dtype=dtype)
    expected = [module(x) for module in modules]
    calls = []
    original = shared_inputs._InputScope.quantize

    def tracked(scope, module, value):
        calls.append(module)
        return original(scope, module, value)

    monkeypatch.setattr(shared_inputs._InputScope, 'quantize', tracked)

    def call():
        with shared_inputs.input_scope(proof, hidden):
            return [module(x) for module in modules]

    actual = call()
    assert len(calls) == (0 if rows <= 128 else 2)
    for left, right in zip(actual, expected):
        assert torch.equal(left.view(torch.int16), right.view(torch.int16))
    for _ in range(4):
        call()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = call()
    x.mul_(.75)
    graph.replay()
    for left, right in zip(output, [module(x) for module in modules]):
        assert torch.equal(left.view(torch.int16), right.view(torch.int16))
    graph.reset()
