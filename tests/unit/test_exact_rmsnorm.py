"""Independent ordinary-module oracles for frozen RMSNorm pointwise fusion."""

from types import SimpleNamespace
import copy

import pytest
import torch

from twinquant.inference.normalization import NativeRMSNorm, install_exact_norms
from twinquant.kernels.normalization import exact_rms_norm


def ordinary(width, dtype, device, family="qwen"):
    if family == "qwen":
        from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm
        model = Qwen3RMSNorm(width, eps=1.e-6)
    else:
        from twinquant.inference.llama import LlamaRMSNorm
        model = LlamaRMSNorm(width, 1.e-6)
    return model.to(device=device, dtype=dtype).eval().requires_grad_(False)


def exact_bits(actual, expected):
    assert actual.dtype == expected.dtype and actual.shape == expected.shape
    assert torch.equal(actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8))


@pytest.mark.parametrize("family", ["qwen", "llama"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_cpu_norm_and_gradient_fallbacks_match_ordinary_module(family, dtype):
    original = ordinary(65, dtype, "cpu", family)
    candidate = NativeRMSNorm(copy.deepcopy(original))
    inputs = torch.randn(3, 65).to(dtype)
    with torch.no_grad():
        exact_bits(candidate(inputs), original(inputs))
        keyword = "hidden_states" if family == "qwen" else "x"
        exact_bits(candidate(**{keyword: inputs}), original(**{keyword: inputs}))
    original.requires_grad_(True)
    candidate.requires_grad_(True)
    x = inputs.clone().requires_grad_()
    y = inputs.clone().requires_grad_()
    original(x).float().square().sum().backward()
    candidate(y).float().square().sum().backward()
    exact_bits(y.grad, x.grad)
    exact_bits(candidate.weight.grad, original.weight.grad)


def test_installation_preserves_weights_names_and_explicit_overrides():
    model = torch.nn.Module()
    model.config = SimpleNamespace(model_type="qwen3")
    model.first = ordinary(128, torch.bfloat16, "cpu")
    model.second = ordinary(128, torch.float16, "cpu", "llama")
    model.hooked = ordinary(128, torch.bfloat16, "cpu")
    model.overridden = ordinary(128, torch.bfloat16, "cpu")
    model.hooked.register_forward_hook(lambda _m, _args, value: value + 1)
    model.overridden.forward = lambda value: value
    weights = {name: value for name, value in model.named_parameters()}
    before = {name: value.clone() for name, value in model.state_dict().items()}
    assert install_exact_norms(model) == 2
    assert isinstance(model.first, NativeRMSNorm) and isinstance(model.second, NativeRMSNorm)
    assert not isinstance(model.hooked, NativeRMSNorm)
    assert not isinstance(model.overridden, NativeRMSNorm)
    assert install_exact_norms(model) == 0
    assert set(model.state_dict()) == set(before)
    for name, value in model.named_parameters():
        assert value is weights[name]
        exact_bits(value, before[name])
    model.config.model_type = "qwen3_moe"
    model.additional = ordinary(128, torch.bfloat16, "cpu")
    assert install_exact_norms(model) == 0


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shape", [
    (128,), (1, 128), (3, 65), (7, 129), (1, 13, 128),
    (1, 128, 4096), (1, 257, 5120), (1, 13, 40, 128),
    (1, 128, 8, 128), (2, 3, 33),
])
@torch.no_grad()
def test_native_norm_exact_for_shapes_and_tails(dtype, shape):
    torch.manual_seed(87129)
    model = ordinary(shape[-1], dtype, "cuda")
    model.weight.uniform_(.2, 1.8)
    inputs = torch.randn(shape, device="cuda", dtype=dtype)
    settings = (torch.are_deterministic_algorithms_enabled(),
                torch.utils.deterministic.fill_uninitialized_memory)
    try:
        torch.use_deterministic_algorithms(True)
        torch.utils.deterministic.fill_uninitialized_memory = True
        expected = model(inputs)
        exact_bits(exact_rms_norm(inputs, model.weight, model.variance_epsilon), expected)
        assert torch.are_deterministic_algorithms_enabled()
        assert torch.utils.deterministic.fill_uninitialized_memory
    finally:
        torch.use_deterministic_algorithms(settings[0])
        torch.utils.deterministic.fill_uninitialized_memory = settings[1]


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("epsilon", [0., 1.e-6, .25, -1.])
@torch.no_grad()
def test_native_norm_nonfinite_and_magnitude_boundaries(dtype, epsilon):
    model = ordinary(128, dtype, "cuda")
    model.variance_epsilon = epsilon
    info = torch.finfo(dtype)
    inputs = torch.zeros(8, 128, device="cuda", dtype=dtype)
    inputs[1] = info.smallest_normal
    inputs[2] = info.max
    inputs[3, ::2] = -0.
    inputs[4] = torch.linspace(-2, 2, 128, device="cuda").to(dtype)
    inputs[5, 0] = float("inf")
    inputs[6, 0] = -float("inf")
    inputs[7, 0] = float("nan")
    # Smallest positive subnormal in either 16-bit format.
    inputs[1, 0] = torch.ones((), device="cuda", dtype=torch.int16).view(dtype)
    exact_bits(exact_rms_norm(inputs, model.weight, epsilon), model(inputs))


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.no_grad()
def test_native_norm_graph_new_inputs_streams_and_lifetime(dtype):
    model = ordinary(128, dtype, "cuda")
    inputs = torch.randn(1, 17, 8, 128, device="cuda", dtype=dtype)
    call = lambda: exact_rms_norm(inputs, model.weight, model.variance_epsilon)
    for _ in range(4):
        call()
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.graph(graph, stream=stream):
        output = call()
    graph.replay()
    exact_bits(output, model(inputs))
    saved = output.clone()
    expected_saved = saved.clone()
    other = torch.cuda.Stream()
    other.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(other):
        inputs.add_(.125)
        graph.replay()
        latest = output.clone()
    torch.cuda.current_stream().wait_stream(other)
    exact_bits(latest, model(inputs))
    graph.reset()
    exact_bits(saved, expected_saved)


@pytest.mark.gpu
@pytest.mark.parametrize("case", ["strided", "negative", "mixed_dtype", "empty", "autocast", "gradient"])
def test_cuda_fallbacks_preserve_eager_behavior(case):
    model = ordinary(128, torch.bfloat16, "cuda")
    inputs = torch.randn(3, 256, device="cuda", dtype=torch.bfloat16)[:, ::2]
    if case != "strided":
        inputs = inputs.contiguous()
    if case == "negative":
        inputs = torch._neg_view(inputs)
    elif case == "mixed_dtype":
        model.float()
    elif case == "empty":
        inputs = inputs[:0]
    elif case == "gradient":
        x = inputs.detach().requires_grad_()
        y = inputs.detach().clone().requires_grad_()
        model(x).float().sum().backward()
        exact_rms_norm(y, model.weight, model.variance_epsilon).float().sum().backward()
        exact_bits(y.grad, x.grad)
        return
    with torch.no_grad(), torch.autocast("cuda", enabled=case == "autocast", dtype=torch.bfloat16):
        exact_bits(exact_rms_norm(inputs, model.weight, model.variance_epsilon), model(inputs))


@pytest.mark.gpu
@torch.no_grad()
def test_native_module_graph_invalidates_epsilon_and_weight():
    from twinquant.evaluation.graph import ExactGraph

    model = NativeRMSNorm(ordinary(128, torch.bfloat16, "cuda"))
    inputs = torch.randn(3, 128, device="cuda", dtype=torch.bfloat16)
    graph = ExactGraph(model, model, min_calls=1, headroom_bytes=0)
    try:
        graph(inputs)
        exact_bits(graph(inputs), model(inputs))
        model.variance_epsilon = .25
        exact_bits(graph(inputs), model(inputs))
        assert graph.stats()["invalidations"] == 1
        model.weight.add_(.125)
        exact_bits(graph(inputs), model(inputs))
        assert graph.stats()["invalidations"] == 2
    finally:
        graph.clear()
