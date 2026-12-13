"""Equal-budget execution: exact routing, QDQ derivatives and bounded updates."""

from dataclasses import asdict, replace

import pytest
import torch
from torch.nn import functional as F

from twinquant.training.pipeline.config import TrainConfig
from twinquant.training.moe.backend import route, install
from twinquant.training.pipeline.manifest import recipe_settings, worker_config


def test_execution_preserves_complete_training_recipe():
    reference = TrainConfig(model_family="qwen3_moe")
    optimized = replace(reference, moe_backend="optimized")
    assert reference.options == optimized.options
    r, a = recipe_settings(reference), recipe_settings(optimized)
    assert r[0] == a[0]
    settings = dict(a[1])
    execution = settings.pop("execution")
    assert execution["moe_backend"] == "optimized" and execution["version"]
    assert settings == r[1]
    o = asdict(optimized.options)
    assert (o["rotation_steps"], o["rotation_length"], o["rotation_accumulation"]) == (120, 4096, 2)
    assert (o["rank_steps"], o["rank_q_only_steps"], o["gptq_samples"], o["gptq_validation_blocks"]) == (128, 96, 32, 8)
    assert (o["qat_steps"], o["qat_length"], o["qat_interval"], o["qat_accumulation"]) == (64, 3840, 16, 2)
    assert (o["qat_ce_weight"], o["qat_kd_weight"], o["qat_temperature"]) == (1, 0.1, 1)
    assert optimized.qat_arithmetic == "qdq"
    for family in ("qwen3", "llama"):
        with pytest.raises(ValueError, match="requires qwen3_moe"):
            replace(optimized, model_family=family)
    with pytest.raises(ValueError, match="retired"):
        worker_config(None, {"settings": {"moe_recipe": {}}})


@pytest.mark.parametrize("tokens", [0, 1, 73])
def test_slot_major_routing_preserves_empty_skewed_experts(tokens):
    indices = torch.tensor([[3, 1], [0, 1], [1, 0]]).repeat(tokens, 1)
    rows, slots, counts = route(indices, 5)
    offset = 0
    for expert, count in enumerate(counts):
        expected_slots, expected_rows = torch.where(indices.T == expert)
        assert torch.equal(rows[offset:offset + count], expected_rows)
        assert torch.equal(slots[offset:offset + count], expected_slots)
        offset += count
    assert offset == indices.numel()


@pytest.mark.gpu
@pytest.mark.parametrize("tokens", [33, 3840, 4096])
def test_qdq_routing_forward_backward_and_factor_losses_exact(tokens):
    from tests.helpers import effective
    from twinquant.training.modeling import qdq_context, iter_linears
    from twinquant.training.stages.qat import attach_transforms, configure_window, TransformTrainingConfig

    models = [effective(depth=1, family="qwen3_moe").cuda() for _ in range(2)]
    for model in models:
        attach_transforms(model)
        configure_window(model, "qsd", 0, TransformTrainingConfig())
        model.train()
    install(models[1])
    indices = torch.tensor([[3, 1], [0, 1], [1, 0]], device="cuda").repeat((tokens + 2) // 3, 1)[:tokens]
    x = torch.randn(tokens, 64, dtype=torch.bfloat16, device="cuda")
    weights = torch.randn(tokens, 2, device="cuda", dtype=x.dtype).softmax(-1)
    leaves, outputs, gradients, losses = [], [], [], []
    upstream = torch.randn_like(x)
    for model in models:
        inputs, routing = x.clone().requires_grad_(), weights.clone().requires_grad_()
        with qdq_context(model, factors=True):
            output = model.model.layers[0].mlp.experts(inputs, indices, routing)
            factors = [m.factor_loss for _, m in iter_linears(model) if m.factor_loss is not None]
            factor_loss = torch.stack(factors).mean()
            (output * upstream).sum().add(factor_loss).backward()
        leaves.append((inputs.grad, routing.grad))
        outputs.append(output.detach())
        losses.append(factor_loss.detach())
        gradients.append({n: p.grad for n, p in model.named_parameters() if p.grad is not None})
    torch.testing.assert_close(outputs[1], outputs[0], atol=0, rtol=0)
    torch.testing.assert_close(losses[1], losses[0], atol=0, rtol=0)
    for a, b in zip(leaves[1], leaves[0]):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    assert gradients[0].keys() == gradients[1].keys()
    for name in gradients[0]:
        torch.testing.assert_close(gradients[1][name], gradients[0][name], atol=0, rtol=0, msg=name)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_batched_update_matches_scalar_and_rejects_nonfinite(device):
    from tests.helpers import effective
    from twinquant.training.stages.qat import (attach_transforms, configure_window, TransformTrainingConfig,
                                               build_optimizer, update_transforms, validate_transforms)
    from twinquant.training.stages.qat.moe_updates import update, validate, gradient_norms

    config = TransformTrainingConfig()
    models = [effective(depth=1, family="qwen3_moe").to(device) for _ in range(2)]
    parameters = []
    for model in models:
        attach_transforms(model)
        parameters.append(configure_window(model, "qsd", 0, config))
    torch.manual_seed(191)
    for name, parameter in parameters[0].items():
        grad = torch.randn_like(parameter)
        for params in parameters:
            params[name].grad = None if ".experts.2." in name else grad.clone()
    expected = {kind: max((float(p.grad.norm()) for n, p in parameters[0].items()
                          if n.endswith(suffix) and p.grad is not None), default=0.0)
                for kind, suffix in (("q", ".Q"), ("s", ".A"), ("alpha", ".log_alpha"), ("d", ".log_delta"))}
    assert gradient_norms(parameters[1]) == expected
    for model, params, step in zip(models, parameters, (update_transforms, update)):
        step(model, params, build_optimizer(params, config), 1, config)
    for name, target in parameters[0].items():
        actual = parameters[1][name]
        relative = (actual.double() - target.double()).norm() / target.double().norm().clamp_min(1e-12)
        assert relative <= 1e-5, (name, float(relative))
    r, a = validate_transforms(models[0]), validate(models[1])
    assert abs(r["maximum_condition"] - a["maximum_condition"]) < 1e-5
    first = next(iter(parameters[1].values()))
    with torch.no_grad():
        first.fill_(float("nan"))
    with pytest.raises(FloatingPointError):
        validate(models[1])


@pytest.mark.gpu
@pytest.mark.parametrize("q_only_steps", [0, 96, 128])
def test_local_cuda_graph_preserves_all_128_updates_and_selection(q_only_steps):
    import copy
    from tests.helpers import tiny
    from twinquant.training.stages.gptq.rank_training import RankTrainingConfig, train_projection, native_reference
    from twinquant.training.quantization.reference import symmetric_quant_qdq

    model = tiny().cuda()
    reference = model.model.layers[0].mlp.gate_proj
    candidate = copy.deepcopy(reference)
    blocks = [torch.randn(16, 64, device="cuda").bfloat16() for _ in range(32)]
    # Empty routed blocks retain their exact position in the fit/validation split.
    blocks[1] = blocks[25] = blocks[1][:0]
    target = native_reference(reference)
    residual = symmetric_quant_qdq(target.e, bits=4, group_size=32)
    config = RankTrainingConfig(q_only_steps=q_only_steps, spread_weight=0.01)
    r = train_projection(reference, blocks, target, residual, config, name="same-expert")
    a = train_projection(candidate, blocks, target, residual, config, name="same-expert", use_graph=True)
    assert r["history"] == a["history"]
    assert r["best"] == a["best"] and r["best_step"] == a["best_step"]
    assert r["gradient_components"] == a["gradient_components"]
    assert r["failure"] == a["failure"] is None
    assert a["history"][-1]["step"] == 128
    for name, value in reference.R.state_dict().items():
        torch.testing.assert_close(candidate.R.state_dict()[name], value, rtol=0, atol=0)
