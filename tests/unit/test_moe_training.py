"""Independent forward/gradient and deployment arithmetic checks for MoE training."""

import pytest
import torch
from torch.nn import functional as F

from twinquant.training.kernels.grouped_training import integer_linear
from twinquant.kernels.runtime import pack_codes, quantize_pack
from twinquant.training.kernels.autograd import linear, dequantize


@pytest.mark.gpu
@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_grouped_integer_forward_and_ste(bits, dtype):
    torch.manual_seed(184)
    sizes = [0, 1, 35, 0, 61]
    ends = torch.tensor(sizes, device="cuda", dtype=torch.int32).cumsum(0, dtype=torch.int32)
    x = torch.randn(sum(sizes), 96, device="cuda", dtype=torch.bfloat16).requires_grad_()
    w = torch.randn(len(sizes), 96, 96, device="cuda").requires_grad_()
    xparts = quantize_pack(x.detach(), bits=bits)
    packed, scales = quantize_pack(w.detach().flatten(0, 1), bits=bits)
    wparts = packed.reshape(len(sizes), 96, -1), scales.reshape(len(sizes), 96, -1)
    actual = integer_linear(x, xparts, wparts, ends, bits=bits, output_dtype=dtype, proxy=w)
    expected = []
    start = 0
    for expert, size in enumerate(sizes):
        if size:
            expected.append(linear(x[start:start + size],
                                   tuple(v[start:start + size] for v in xparts),
                                   tuple(v[expert] for v in wparts), bits=bits,
                                   out_features=96, output_dtype=dtype))
        start += size
    torch.testing.assert_close(actual, torch.cat(expected), atol=0, rtol=0)
    gradient = torch.randn_like(actual)
    actual.backward(gradient)
    xd = dequantize(*xparts, bits, 96)
    wd = dequantize(packed, scales, bits, 96).reshape_as(w)
    start = 0
    for expert, size in enumerate(sizes):
        g = gradient[start:start + size].float()
        torch.testing.assert_close(x.grad[start:start + size],
                                   (g @ wd[expert]).to(x.dtype), atol=2e-3, rtol=2e-3)
        torch.testing.assert_close(w.grad[expert], g.T @ xd[start:start + size],
                                   atol=2e-4, rtol=2e-5)
        start += size




@pytest.mark.gpu
def test_grouped_residual_preserves_bf16_chunked_backward():
    torch.manual_seed(419)
    sizes, width, outputs = [35, 0, 17], 256, 768
    ends = torch.tensor(sizes, device="cuda", dtype=torch.int32).cumsum(0, dtype=torch.int32)
    x = torch.randn(sum(sizes), width, device="cuda", dtype=torch.bfloat16).requires_grad_()
    other = x.detach().clone().requires_grad_()
    w = torch.randn(len(sizes), outputs, width, device="cuda").requires_grad_()
    target = w.detach().clone().requires_grad_()
    xp = quantize_pack(x.detach(), bits=4)
    packed, scales = quantize_pack(w.detach().flatten(0, 1), bits=4)
    wp = packed.reshape(len(sizes), outputs, -1), scales.reshape(len(sizes), outputs, -1)
    actual = integer_linear(x, xp, wp, ends, bits=4, output_dtype=x.dtype,
                            proxy=w, input_chunk_rows=256)
    expected, offset = [], 0
    for expert, size in enumerate(sizes):
        if size:
            row = other[offset:offset + size]
            parts = tuple(v[offset:offset + size] for v in xp)
            expected.append(torch.cat([
                linear(row, parts, tuple(v[expert, start:start + 256] for v in wp),
                       bits=4, out_features=256, output_dtype=x.dtype,
                       weight_proxy=target[expert, start:start + 256])
                for start in range(0, outputs, 256)], -1))
        offset += size
    expected = torch.cat(expected)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    gradient = torch.randn_like(actual)
    actual.backward(gradient)
    expected.backward(gradient)
    torch.testing.assert_close(x.grad, other.grad, atol=0, rtol=0)
    torch.testing.assert_close(w.grad, target.grad, atol=2e-4, rtol=2e-5)


@pytest.mark.gpu
def test_grouped_training_projection_routes_gradients_and_export():
    from tests.helpers import effective
    from twinquant.training.stages.qat import attach_transforms, configure_window, TransformTrainingConfig
    from twinquant.training.modeling.integer import configure_arithmetic
    from twinquant.training.moe.grouped_experts import GroupedTrainingExperts

    reference = effective(depth=1, family="qwen3_moe").cuda()
    candidate = effective(depth=1, family="qwen3_moe").cuda()
    for model in (reference, candidate):
        configure_arithmetic(model, "integer")
        attach_transforms(model)
        configure_window(model, "qsd", 0, TransformTrainingConfig())
        model.train()
    original = reference.model.layers[0].mlp.experts
    grouped = GroupedTrainingExperts(candidate.model.layers[0].mlp.experts).train()
    # Expert 2 is empty, with highly unequal loads on the remaining experts.
    indices = torch.tensor([[3, 1], [0, 1], [1, 0]], device="cuda").repeat(11, 1)
    x = torch.randn(len(indices), 64, dtype=torch.bfloat16, device="cuda").requires_grad_()
    other = x.detach().clone().requires_grad_()
    w = torch.randn(len(indices), 2, device="cuda", dtype=x.dtype).softmax(-1).detach().requires_grad_()
    ow = w.detach().clone().requires_grad_()
    expected, actual = original(x, indices, w), grouped(other, indices, ow)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    gradient = torch.randn_like(actual)
    expected.backward(gradient)
    actual.backward(gradient)
    for a, b in ((other.grad, x.grad), (ow.grad, w.grad)):
        relative = (a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-8)
        assert relative < 0.01
        assert F.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0) > 0.999
    for (name, value), (_, target) in zip(grouped.named_parameters(), original.named_parameters()):
        if not value.requires_grad:
            assert value.grad is None
        elif target.grad is not None:
            assert value.grad is not None and torch.isfinite(value.grad).all(), name
    # Validation caches must be invalidated by in-place transform updates.
    with torch.no_grad():
        before = grouped(other, indices, ow)
        torch.testing.assert_close(before, actual.detach(), rtol=0, atol=0)
        grouped[1].gate_proj.R.A.add_(0.03)
        after = grouped(other, indices, ow)
        assert not torch.equal(before, after)
        state = {key: value.clone() for key, value in grouped.state_dict().items()}
        grouped.load_state_dict(state, assign=True)
        torch.testing.assert_close(grouped(other, indices, ow), after, rtol=0, atol=0)
















@pytest.mark.gpu
def test_grouped_integer_after_transform_updates_exports_exactly():
    from tests.helpers import effective
    from twinquant.training.modeling.integer import configure_arithmetic
    from twinquant.training.moe.grouped_experts import install_grouped_training
    from twinquant.training.stages.qat import attach_transforms, materialize_transforms
    from twinquant.training.modeling import iter_linears
    from twinquant.exporting.convert import materialize_integer

    model = effective(depth=2, family="qwen3_moe").cuda().eval()
    configure_arithmetic(model, "integer")
    attach_transforms(model)
    install_grouped_training(model)
    with torch.no_grad():
        for _, module in iter_linears(model):
            if module.packed_weight_bits == 4:
                module.R.A.add_(torch.randn_like(module.R.A) * 0.003)
                module.R.log_alpha.add_(0.005)
        model.model.layers[0].smooth_mlp.log_delta.add_(0.01)
        ids = torch.arange(3, 36, device="cuda")[None]
        expected = model(ids).logits
        materialize_transforms(model)
        torch.testing.assert_close(model(ids).logits, expected, rtol=0, atol=0)
        materialize_integer(model)
        torch.testing.assert_close(model(ids).logits, expected, rtol=0, atol=0)
