"""Regression cases to install with the next Graph-state candidate."""

import pytest
import torch

from twinquant.evaluation.graph import ExactGraph


@pytest.mark.gpu
@pytest.mark.parametrize("mutation", ["storage", "transpose", "shape", "activation", "child_training"])
@torch.no_grad()
def test_replay_detects_storage_layout_and_child_changes(mutation):
    activation = torch.nn.Dropout(.5) if mutation == "child_training" else torch.nn.Tanh()
    model = torch.nn.Sequential(torch.nn.Linear(8, 8, bias=False), activation).cuda().eval().requires_grad_(False)
    model[0].weight.copy_(torch.arange(64, device="cuda").reshape(8, 8) / 64)
    inputs = torch.arange(16, device="cuda").float().reshape(2, 8) / 64 + .1
    graph = ExactGraph(model, model, min_calls=1, headroom_bytes=0)
    graph(inputs)
    original = graph(inputs)
    assert graph.stats()["captures"] == graph.stats()["replays"] == 1
    held_storage = model[0].weight.detach()
    try:
        if mutation == "storage":
            model[0].weight.data = model[0].weight.clone() + .25
        elif mutation == "transpose":
            model[0].weight.data = model[0].weight.transpose(0, 1)
        elif mutation == "shape":
            model[0].weight.data = model[0].weight.reshape(16, 4)
        elif mutation == "activation":
            model[1] = torch.nn.Sigmoid().eval()
        elif mutation == "child_training":
            model[1].train()
        if mutation == "shape":
            with pytest.raises(RuntimeError):
                model(inputs)
            with pytest.raises(RuntimeError):
                graph(inputs)
        elif mutation == "child_training":
            actual = graph(inputs)
            assert torch.all((actual == 0) | (actual == original * 2))
            assert graph.stats()["unsupported_calls"] == 1
            assert not graph.graphs
        else:
            assert torch.equal(graph(inputs), model(inputs))
            assert graph.stats()["invalidations"] == 1
    finally:
        graph.clear()
        del held_storage


@pytest.mark.gpu
@torch.no_grad()
def test_replay_detects_module_alias_and_norm_epsilon():
    class AliasedNorm(torch.nn.Module):
        def __init__(self):
            super().__init__()
            left, right = torch.nn.Tanh(), torch.nn.Sigmoid()
            self.alias, self.left, self.right = left, left, right
            self.variance_epsilon = 1.e-6

        def forward(self, value):
            normalized = value * torch.rsqrt(value.square().mean(-1, keepdim=True) + self.variance_epsilon)
            return self.alias(normalized)

    model = AliasedNorm().cuda().eval()
    inputs = torch.arange(16, device="cuda").float().reshape(2, 8) / 16
    graph = ExactGraph(model, model, min_calls=1, headroom_bytes=0)
    try:
        graph(inputs)
        assert torch.equal(graph(inputs), model(inputs))
        model.alias = model.right
        assert torch.equal(graph(inputs), model(inputs))
        assert graph.stats()["invalidations"] == 1
        model.variance_epsilon = .25
        assert torch.equal(graph(inputs), model(inputs))
        assert graph.stats()["invalidations"] == 2
    finally:
        graph.clear()


@pytest.mark.gpu
@torch.no_grad()
def test_unversioned_model_uses_eager_and_observes_updates():
    with torch.inference_mode():
        model = torch.nn.Linear(8, 8, bias=False).cuda().eval().requires_grad_(False)
    inputs = torch.randn(2, 8, device="cuda")
    graph = ExactGraph(model, model, min_calls=1, headroom_bytes=0)
    try:
        assert torch.equal(graph(inputs), model(inputs))
        with torch.inference_mode():
            model.weight.add_(.25)
        assert torch.equal(graph(inputs), model(inputs))
        assert not graph.graphs
        assert graph.stats()["unsupported_calls"] == 2
    finally:
        graph.clear()


@pytest.mark.gpu
@torch.no_grad()
def test_requires_grad_change_bypasses_existing_graph():
    model = torch.nn.Linear(8, 8).cuda().eval().requires_grad_(False)
    inputs = torch.randn(2, 8, device="cuda")
    graph = ExactGraph(model, model, min_calls=1, headroom_bytes=0)
    try:
        graph(inputs)
        graph(inputs)
        model.weight.requires_grad_(True)
        assert torch.equal(graph(inputs), model(inputs))
        assert graph.stats()["unsupported_calls"] == 1
        assert not graph.graphs
    finally:
        graph.clear()


@pytest.mark.parametrize("mutation", ["shape", "stride", "negative", "conjugate", "empty_shape"])
def test_native_signature_covers_views_and_empty_shapes(mutation):
    from twinquant.kernels.runtime import tensor_signature

    dtype = torch.complex64 if mutation == "conjugate" else torch.float32
    value = torch.arange(64).to(dtype).reshape(8, 8)
    if mutation == "empty_shape":
        value = torch.empty(0, 3)
    original = tensor_signature([value])
    if mutation == "shape":
        value.data = value.reshape(16, 4)
    elif mutation == "stride":
        value.data = value.transpose(0, 1)
    elif mutation == "negative":
        value.data = torch._neg_view(value)
    elif mutation == "conjugate":
        value.data = value.conj()
    else:
        value.data = value.reshape(0, 7)
    changed = tensor_signature([value])
    assert original != changed
    assert tensor_signature([value]) == changed


def test_training_signature_still_rejects_unversioned_tensors():
    from twinquant.kernels.runtime import tensor_signature

    with torch.inference_mode():
        value = torch.ones(3)
    with pytest.raises(RuntimeError, match="version"):
        tensor_signature([value])


def test_graph_state_tracks_buffer_slots_and_alias_edges():
    model = torch.nn.Module().eval()
    left, right = torch.nn.Tanh().eval(), torch.nn.Sigmoid().eval()
    model.alias, model.left, model.right = left, left, right
    model.register_buffer("first", torch.ones(3))
    graph = ExactGraph(model, model)
    before = graph._state()
    model.alias = right
    assert graph._state() != before
    before = graph._state()
    value = model._buffers.pop("first")
    model.register_buffer("second", value)
    assert graph._state() != before
    model.variance_epsilon = 1.e-6
    before = graph._state()
    model.variance_epsilon = .25
    assert graph._state() != before


def test_signature_reports_unsupported_storage_only_when_requested():
    from twinquant.kernels.runtime import tensor_signature

    for value in (torch.empty(3, device="meta"), torch.eye(3).to_sparse()):
        with pytest.raises(RuntimeError, match="versioned strided"):
            tensor_signature([value])
        state, flags = tensor_signature([value], allow_unsupported=True)
        assert state and flags & 8


@pytest.mark.gpu
@torch.no_grad()
def test_forward_hook_change_invalidates_capture():
    model = torch.nn.Linear(8, 8).cuda().eval().requires_grad_(False)
    inputs = torch.randn(2, 8, device="cuda")
    graph = ExactGraph(model, model, min_calls=1, headroom_bytes=0)
    hook = None
    try:
        graph(inputs)
        graph(inputs)
        hook = model.register_forward_hook(lambda _m, _args, output: output + 1)
        assert torch.equal(graph(inputs), model(inputs))
        assert graph.stats()["invalidations"] == 1
        hook.remove()
        hook = None
        assert torch.equal(graph(inputs), model(inputs))
        assert graph.stats()["invalidations"] == 2
    finally:
        if hook is not None:
            hook.remove()
        graph.clear()
