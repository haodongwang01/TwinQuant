"""Correctness and stopping gates for equal-budget acceleration candidates."""

import copy
import math
from pathlib import Path
import sys

import pytest
import torch

from twinquant.training.moe.rotation import install_batched_rotation
from twinquant.training.rotations.optimizers import SGDG
from tests.workers.moe_acceleration import PilotBudget, forecast, HISTORICAL


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("contiguous", [True, False])
@pytest.mark.parametrize("graphs", [False, pytest.param(True, marks=pytest.mark.gpu)])
def test_batched_sgdg_full_schedule_sparse_state_and_resume(strict_cuda_execution, device, contiguous, graphs):
    if graphs and device == "cpu":
        pytest.skip("Graph candidate requires CUDA")
    torch.manual_seed(119)
    reference = [torch.nn.Parameter(torch.linalg.qr(torch.randn(n, n, device=device))[0])
                 for n in (128, 64, 64, 64)]
    if contiguous:
        reference = [torch.nn.Parameter(p.detach().contiguous()) for p in reference]
    actual = [torch.nn.Parameter(p.detach().clone()) for p in reference]
    initial = [p.detach().double().clone() for p in reference]
    optimizers = [SGDG(values, lr=5e-5, stiefel=True, momentum=0.5, retraction_interval=100)
                  for values in (reference, actual)]
    install_batched_rotation(optimizers[1:], graphs=graphs)
    for step in range(120):
        previous = [[p.detach().double().clone() for p in values] for values in (reference, actual)]
        for index, (a, b) in enumerate(zip(reference, actual)):
            gradient = torch.randn_like(a)
            a.grad = gradient if index != 3 and (index != 2 or step % 7) else None
            b.grad = None if a.grad is None else gradient.clone()
        for optimizer in optimizers:
            rng = torch.cuda.get_rng_state_all() if device == "cuda" else [torch.get_rng_state()]
            optimizer.step()
            after = torch.cuda.get_rng_state_all() if device == "cuda" else [torch.get_rng_state()]
            for actual_rng, expected_rng in zip(after, rng):
                torch.testing.assert_close(actual_rng, expected_rng, rtol=0, atol=0)
        if step == 60:
            snapshot = copy.deepcopy(optimizers[1].state_dict())
            replacement = SGDG(actual, lr=5e-5, stiefel=True, momentum=0.5, retraction_interval=100)
            install_batched_rotation([replacement], graphs=graphs)
            replacement.load_state_dict(snapshot)
            optimizers[1] = replacement
        for index, (a, b, before) in enumerate(zip(reference, actual, initial)):
            relative = (a.double() - b.double()).norm() / a.double().norm()
            assert relative <= 1e-5, (step, float(relative))
            expected_update, actual_update = a.double() - before, b.double() - before
            if expected_update.norm():
                relative = (actual_update - expected_update).norm() / expected_update.norm()
                assert relative <= 1e-5, (step, float(relative))
            else:
                torch.testing.assert_close(actual_update, expected_update, rtol=0, atol=0)
            from tests.workers.moe_qdq_probe import error

            numeric = error(b.double() - previous[1][index], a.double() - previous[0][index])
            assert numeric["relative_l2"] <= 1e-5 and numeric["cosine"] >= 0.999999, (step, numeric)
        for a, b in zip(reference[:3], actual[:3]):
            if a not in optimizers[0].state:
                continue
            left, right = optimizers[0].state[a], optimizers[1].state[b]
            assert left["retraction_step"] == right["retraction_step"]
            torch.testing.assert_close(left["momentum_buffer"], right["momentum_buffer"],
                                       rtol=1e-4, atol=2e-5)
    assert reference[3] not in optimizers[0].state and actual[3] not in optimizers[1].state
    assert optimizers[0].state[reference[1]]["retraction_step"] == 120


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_fast_cache_tracks_values_replacements_structure_and_grad_flags(device):
    from tests.helpers import effective
    from twinquant.training.modeling.cache import FrozenProjection, enable_fast_metadata

    model = effective(depth=1, family="qwen3_moe").to(device)
    enable_fast_metadata(model)
    module = model.model.layers[0].mlp.experts[0].gate_proj
    cache = FrozenProjection()
    x = torch.randn(5, 64, dtype=torch.bfloat16, device=device)
    original = cache.signature(module, x)
    assert original == cache.signature(module, x)
    with torch.no_grad():
        module.R.A.add_(0.01)
    changed = cache.signature(module, x)
    assert changed != original
    module.R.A = torch.nn.Parameter(module.R.A.detach().clone(), requires_grad=False)
    replaced = cache.signature(module, x)
    assert replaced != changed
    module.R.A.requires_grad_(True)
    trainable = cache.signature(module, x)
    assert trainable[1] and trainable != replaced
    module.R.A.requires_grad_(False)
    before = cache.signature(module, x)
    module.register_buffer("guard_test", torch.zeros(1, device=device))
    assert cache.signature(module, x) != before
    before = cache.signature(module, x)
    module.guard_test = None
    assert cache.signature(module, x) != before
    before = cache.signature(module, x)
    module.guard_test = torch.zeros(1, device=device)
    assert cache.signature(module, x) != before
    before = cache.signature(module, x)
    module.R = copy.deepcopy(module.R)
    assert cache.signature(module, x) != before
    before = cache.signature(module, x)
    module.load_state_dict(module.state_dict(), assign=True)
    assert cache.signature(module, x) != before


def test_forecast_never_promotes_local_or_unmeasured_speedups():
    reference = forecast({})
    assert not reference["performance_passed"]
    local_only = forecast({"gptq": {"samples": [1, 1, 1], "units": 1}})
    assert not local_only["performance_passed"]
    assert local_only["stages"]["train"]["seconds"] == HISTORICAL["train"]
    with pytest.raises(ValueError, match="three"):
        forecast({"train": {"samples": [1], "units": 1}})
    candidate = forecast({name: {"samples": [seconds / 4] * 3, "units": 1}
                          for name, seconds in HISTORICAL.items()})
    assert candidate["performance_passed"]
    assert candidate["whole_pipeline_speedup"] is None


def test_sparse_rotation_checkpoint_keeps_unobserved_optimizer_states_absent(tmp_path):
    from tests.helpers import native_moe as native
    from twinquant.training.modeling import adapt_model
    from twinquant.training.stages.rotation.distributed import configure_trainables, build_optimizers
    from twinquant.training.stages.rotation.checkpoint import save_checkpoint, load_checkpoint

    model = adapt_model(native())
    rates = configure_trainables(model, "rotate")
    optimizers = build_optimizers(model, rates)
    for name, parameter in model.named_parameters():
        if parameter.requires_grad and ".experts.3." not in name:
            parameter.grad = torch.randn_like(parameter) * 0.01
    for optimizer in optimizers:
        optimizer.step()
    parameters = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    expected = [copy.deepcopy(o.state_dict()) for o in optimizers]
    save_checkpoint(tmp_path / "checkpoint", model, optimizers,
                    {"fingerprint": "sparse-state", "stage_name": "rotate"})
    restored = adapt_model(native())
    restored_optimizers = build_optimizers(restored, configure_trainables(restored, "rotate"))
    load_checkpoint(tmp_path / "checkpoint", restored, fingerprint="sparse-state",
                    optimizers=restored_optimizers)
    for name, p in restored.named_parameters():
        if name in parameters:
            torch.testing.assert_close(p, parameters[name], rtol=0, atol=0)
    for before, optimizer in zip(expected, restored_optimizers):
        after = optimizer.state_dict()
        assert before["param_groups"] == after["param_groups"]
        assert before["state"].keys() == after["state"].keys()
        for parameter, values in before["state"].items():
            assert values.keys() == after["state"][parameter].keys()
            for name, value in values.items():
                if isinstance(value, torch.Tensor):
                    torch.testing.assert_close(after["state"][parameter][name], value, rtol=0, atol=0)
                else:
                    assert after["state"][parameter][name] == value


@pytest.mark.gpu
@pytest.mark.parametrize("coordinates", ["effective", "native"])
@pytest.mark.parametrize("tokens", [33, 257, 4096])
@pytest.mark.parametrize("frozen", [False, True])
def test_grouped_qdq_expert_forward_gradients_and_inactive_states(coordinates, tokens, frozen):
    from tests.helpers import effective
    from tests.helpers import native_moe as native
    from twinquant.training.modeling import adapt_model, iter_linears, qdq_context
    from twinquant.training.stages.rotation.distributed import configure_trainables
    from twinquant.training.moe.qdq_experts import install_grouped_qdq
    from twinquant.training.stages.qat import attach_transforms, configure_window, TransformTrainingConfig
    from twinquant.training.quantization.reference import symmetric_quant_reference
    from tests.workers.moe_qdq_probe import error

    def create():
        if coordinates == "native":
            model = adapt_model(native(depth=1)).cuda()
            for _, module in iter_linears(model):
                module.initialize_scales()
            configure_trainables(model, "rotate")
        else:
            model = effective(depth=1, family="qwen3_moe").cuda()
            attach_transforms(model)
            configure_window(model, "qsd", 0, TransformTrainingConfig())
        if frozen:
            model.requires_grad_(False)
        return model.train()

    models = [create(), create()]
    install_grouped_qdq(models[1])
    torch.manual_seed(381)
    width = models[0].config.hidden_size
    x = torch.randn(tokens, width, device="cuda", dtype=torch.bfloat16)
    ids = torch.tensor([[3, 1], [0, 1], [1, 0]], device="cuda").repeat((tokens + 2) // 3, 1)[:tokens]
    routing = torch.randn(tokens, 2, device="cuda", dtype=x.dtype).softmax(-1)
    upstream = torch.randn_like(x)
    outputs, gradients, factors, quantization = [], [], [], []
    for model in models:
        records, calls = {}, {}
        for name, module in iter_linears(model):
            if ".mlp.experts." not in name:
                continue
            role = name.rsplit(".", 1)[1]
            original = module.activation_qdq

            def observe(value, group_size, *, owner=module, role=role, original=original):
                stage = calls.get(id(owner), 0)
                calls[id(owner)] = stage + 1
                reference = symmetric_quant_reference(value, bits=owner.train_act_bits, group_size=group_size)
                records.setdefault((role, stage), []).append((reference.codes, reference.scales))
                return original(value, group_size)

            module.activation_qdq = observe
        inputs, weights = x.clone().requires_grad_(), routing.clone().requires_grad_()
        with qdq_context(model, factors=coordinates == "native" and not frozen):
            y = model.model.layers[0].mlp.experts(inputs, ids, weights)
            collected = [m.factor_loss for _, m in iter_linears(model) if m.factor_loss is not None]
            auxiliary = torch.stack(collected).mean() if collected else y.new_zeros(())
            (y * upstream).sum().add(auxiliary).backward()
            factors.append(auxiliary.detach())
        outputs.append(y.detach())
        gradients.append({"input": inputs.grad, "routing": weights.grad,
                          **{name: p.grad for name, p in model.named_parameters() if p.grad is not None}})
        quantization.append({key: (torch.cat([row[0] for row in values]), torch.cat([row[1] for row in values]))
                             for key, values in records.items()})
    assert gradients[0].keys() == gradients[1].keys()
    assert error(outputs[1], outputs[0])["relative_l2"] <= 1e-4
    torch.testing.assert_close(factors[1], factors[0], rtol=0, atol=0)
    assert quantization[0].keys() == quantization[1].keys()
    for key, expected in quantization[0].items():
        for actual, target in zip(quantization[1][key], expected):
            torch.testing.assert_close(actual, target, rtol=0, atol=0, msg=str(key))
    for name, target in gradients[0].items():
        measure = error(gradients[1][name], target)
        assert measure["relative_l2"] <= 1e-4 and measure["cosine"] >= 0.999999, (name, measure)
    assert not any(".experts.2." in name for name in gradients[1])
    if frozen:
        assert len(models[1].model.layers[0].mlp.experts._qdq_prepared) == 3


def test_pilot_budget_stops_and_charges_failed_jobs(tmp_path):
    from tests.workers.common import read

    budget = PilotBudget(tmp_path, limit=2)
    with pytest.raises(TimeoutError):
        budget.run("timeout", [sys.executable, "-c", "import time; time.sleep(10)"], timeout=0.1)
    state = read(tmp_path / "pilot_budget.json")
    assert state["charged_seconds"] >= 0.1 and state["active_child"] is None
    assert state["jobs"][0]["status"] == "interrupted"
    assert budget.run("failure", [sys.executable, "-c", "raise SystemExit(3)"]) == 3
    state = read(tmp_path / "pilot_budget.json")
    assert state["jobs"][1]["status"] == "failed"


def test_complete_forecast_requires_unchanged_full_work_and_overheads():
    from tests.workers.moe_forecast import full_forecast

    rotation = {"scope": "full_loss_diagnostic", "mode": "rotation", "world_size": 2,
                "status": "complete", "setup_seconds": 300, "block_length": 4096,
                "accumulation": 2, "steps": [{"seconds": 30}] * 3}
    qat = {"scope": "full_loss_diagnostic", "mode": "qat", "world_size": 2,
           "status": "complete", "setup_seconds": 200, "training_tokens": 3840,
           "config": {"steps": 64, "accumulation": 2, "window_size": 4, "interval": 16,
                      "ce_weight": 1, "kl_weight": 0.1, "temperature": 1, "teacher_mode": "full",
                      "arithmetic": "qdq", "frozen_gemm": "chunked"},
           "windows": [{"start": start, "steps": [
               {"step": step, "seconds": 5,
                "gradient_alignment": {"measured": True} if step == 1 else None,
                "phases": {"gradient_diagnostics": 1} if step == 1 else {}}
               for step in range(1, 5)]} for start in range(0, 48, 4)]}
    historical = {"other_seconds": 500, "windows": {str(i): {
        "prefix": 200, "checkpoint": 35, "validation": 1000, "training_probe": 500}
        for i in range(12)}}
    auxiliary = {"scope": "full_rotation_auxiliary", "status": "complete", "world_size": 2,
                 "workload": {"diagnostics": 7, "checkpoints": 6, "finalization": 1},
                 "replayed_update_exact": True,
                 "diagnostics": [{"seconds": v} for v in (11, 13, 12)],
                 "checkpoints": [{"seconds": v} for v in (100, 110, 105)],
                 "finalization": [{"seconds": v} for v in (140, 150, 160)]}
    result = full_forecast(rotation, qat, historical, auxiliary)
    assert result["performance_passed"]
    assert result["stages"]["rotate"]["seconds"] == 1.1 * (300 + 120 * 30 + 7 * 13 + 6 * 110 + 160)
    assert result["stages"]["gptq"]["seconds"] == HISTORICAL["gptq"]
    assert result["stages"]["train"]["windows"]["0"]["validation"] == 1000
    partial = copy.deepcopy(qat)
    partial["windows"] = partial["windows"][:3]
    with pytest.raises(ValueError, match="twelve"):
        full_forecast(rotation, partial, historical, auxiliary)
    changed = copy.deepcopy(qat)
    changed["config"]["steps"] = 32
    with pytest.raises(ValueError, match="workload"):
        full_forecast(rotation, changed, historical, auxiliary)
    changed = copy.deepcopy(qat)
    changed["windows"][0]["steps"][0].pop("gradient_alignment")
    with pytest.raises(ValueError, match="diagnostic"):
        full_forecast(rotation, changed, historical, auxiliary)
    costly = copy.deepcopy(historical)
    costly["other_seconds"] = 100000
    assert not full_forecast(rotation, qat, costly, auxiliary)["performance_passed"]
    measured = copy.deepcopy(qat)
    measured["windows"][0]["incremental_prefix"] = {
        "scope": "incremental_prefix", "start": 0, "end": 4,
        "blocks_total": 160, "block_length": 3840,
        "samples": [{"seconds": v} for v in (2., .1, .2, .1)]}
    result = full_forecast(rotation, measured, historical, auxiliary)
    assert result["stages"]["train"]["windows"]["1"]["prefix"] == 2 + 159 * .2
    assert result["stages"]["train"]["windows"]["0"]["prefix"] == 200
    measured["windows"][0]["incremental_prefix"]["block_length"] = 2048
    with pytest.raises(ValueError, match="prefix workload"):
        full_forecast(rotation, measured, historical, auxiliary)
    invalid = copy.deepcopy(qat)
    invalid["windows"][0]["steps"][0]["seconds"] = float("nan")
    with pytest.raises(ValueError, match="positive and finite"):
        full_forecast(rotation, invalid, historical, auxiliary)
    with pytest.raises(ValueError, match="auxiliary"):
        full_forecast(rotation, qat, historical, {})
    incomplete = copy.deepcopy(auxiliary)
    incomplete["workload"]["diagnostics"] = 6
    with pytest.raises(ValueError, match="auxiliary"):
        full_forecast(rotation, qat, historical, incomplete)
    invalid = copy.deepcopy(auxiliary)
    invalid["checkpoints"][1]["seconds"] = float("nan")
    with pytest.raises(ValueError, match="positive and finite"):
        full_forecast(rotation, qat, historical, invalid)


def test_forecast_evidence_requires_current_source():
    from tests.workers.moe_forecast import promotion_gate
    from tests.workers.common import BASELINE_SECONDS

    with pytest.raises(ValueError, match="contract"):
        promotion_gate({"passed": True, "estimated_speedup": 100})
    with pytest.raises(ValueError, match="current source"):
        promotion_gate({"format": "moe_equal_budget_acceleration_v1", "passed": True,
                        "source_sha256": "stale"})


def test_numeric_comparison_checks_actual_updates_and_absent_gradients():
    from tests.workers.moe_compare import compare

    before = {"p": torch.ones(4)}
    reference = {"p": {"parameter": before["p"] + 0.01, "gradient": None}}
    assert compare(reference, reference, before)["passed"]
    changed = copy.deepcopy(reference)
    changed["p"]["gradient"] = torch.zeros(4)
    assert not compare(reference, changed, before)["passed"]
    changed = copy.deepcopy(reference)
    changed["p"]["parameter"][0] += 1e-6
    report = compare(reference, changed, before)
    assert report["worst"]["parameter"]["relative_l2"] < 1e-5
    assert not report["passed"] and report["worst"]["update"]["relative_l2"] > 1e-5




@pytest.mark.gpu
@pytest.mark.parametrize("bits,block", [(4, 1), (8, 1), (4, 4)])
def test_fused_lsq_preserves_codes_clipping_ties_and_gradient_rounding(bits, block):
    from twinquant.training.quantization.scales import LearnedPackedScaleMaster
    from twinquant.training.kernels.frozen_lsq import frozen_lsq

    torch.manual_seed(321)
    master = LearnedPackedScaleMaster(torch.randn(280, 96, device="cuda"), group_size=32,
                                      block_size=block, bits=bits, code_mode="dynamic_lsq").requires_grad_(False)
    for start, rows in ((0, 280), (3, 257)):
        scale = master._expanded_scale(master.fp16_scale_ste(), row_start=start,
                                       row_end=start + rows, device=torch.device("cuda"))
        ratios = torch.tensor([-200., -128., -8., -7.5, -0.5, 0., 0.5, 6.5, 7., 127., 200.], device="cuda")
        value = torch.randn(rows, 96, device="cuda") * 3
        value[:, :len(ratios)] = ratios * scale[:, :len(ratios)]
        gradient = torch.randn_like(value) * 1.17
        a, b = value.clone().requires_grad_(), value.clone().requires_grad_()
        expected, actual = master(a, row_start=start), frozen_lsq(master, b, start)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        expected.backward(gradient)
        actual.backward(gradient)
        torch.testing.assert_close(b.grad, a.grad, rtol=0, atol=0)
    previous = master._moe_frozen_scale[1]
    with torch.no_grad():
        master.log_scale.add_(0.1)
    torch.testing.assert_close(frozen_lsq(master, value, start), master(value, row_start=start), rtol=0, atol=0)
    assert master._moe_frozen_scale[1] is not previous
    master.log_scale.requires_grad_(True)
    assert frozen_lsq(master, value, start) is None
    assert not hasattr(master, "_moe_frozen_scale")


@pytest.mark.gpu
@pytest.mark.parametrize("index", [0, 1])
def test_fused_lsq_launches_on_operand_device_with_another_device_current(index, monkeypatch):
    if torch.cuda.device_count() < 2:
        pytest.skip("Two CUDA devices are required")
    from twinquant.training.kernels import frozen_lsq as implementation
    from twinquant.training.quantization.scales import LearnedPackedScaleMaster

    kernel, launches = implementation._lsq, []

    class CheckedLaunch:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                assert torch.cuda.current_device() == args[0].device.index
                launches.append(torch.cuda.current_device())
                return kernel[grid](*args, **kwargs)
            return launch

    monkeypatch.setattr(implementation, "_lsq", CheckedLaunch())
    device = torch.device(f"cuda:{index}")
    with torch.cuda.device(1 - index):
        value = torch.randn(257, 96, device=device)
        master = LearnedPackedScaleMaster(value, group_size=32, bits=4,
                                          code_mode="dynamic_lsq").requires_grad_(False)
        a, b = value.clone().requires_grad_(), value.clone().requires_grad_()
        target = torch.randn_like(value)
        expected = master(a)
        actual = implementation.frozen_lsq(master, b)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        expected.backward(target)
        actual.backward(target)
        torch.testing.assert_close(b.grad, a.grad, rtol=0, atol=0)
        assert torch.cuda.current_device() == 1 - index
    assert launches == [index, index]


@pytest.mark.gpu
@pytest.mark.parametrize("inverse", [False, True])
def test_polar_graph_keeps_outstanding_inputs_outputs_and_native_gradients(inverse):
    from twinquant.training.rotations.algebra import PolarRotateModule
    from twinquant.training.kernels.polar_graph import polar

    torch.manual_seed(137)
    expected = [PolarRotateModule(64, dtype=torch.float32, device="cuda") for _ in range(4)]
    with torch.no_grad():
        for module in expected:
            module.Q.copy_(torch.linalg.qr(torch.randn_like(module.Q))[0])
            module.A.normal_(0, 0.02)
            module.log_alpha.fill_(0.07)
    actual = copy.deepcopy(expected)
    reference = [((m.R(), m.R_inv()) if inverse else (m.R(),)) for m in expected]
    values = [polar(m, inverse=inverse) for m in actual]
    gradients = [[torch.randn_like(value) for value in row] for row in reference]
    for target, output in zip(reference, values):
        for left, right in zip(target, output):
            torch.testing.assert_close(right, left, rtol=0, atol=0)
    for outputs in (reference, values):
        sum((value * gradient).sum() for row, grads in zip(outputs, gradients)
            for value, gradient in zip(row, grads)).backward()
    for left, right in zip(expected, actual):
        for target, result in zip(left.parameters(), right.parameters()):
            torch.testing.assert_close(result.grad, target.grad, rtol=0, atol=0)


@pytest.mark.gpu
def test_polar_graph_lazy_capture_inside_nonreentrant_checkpoint():
    from torch.utils.checkpoint import checkpoint
    from twinquant.training.rotations.algebra import PolarRotateModule
    from twinquant.training.kernels.polar_graph import polar, _GRAPHS

    _GRAPHS.clear()
    torch.manual_seed(291)
    left = PolarRotateModule(64, dtype=torch.float32, device="cuda")
    with torch.no_grad():
        left.A.normal_(0, 0.01)
    right = copy.deepcopy(left)
    inputs = [torch.randn(33, 64, device="cuda").requires_grad_()]
    inputs.append(inputs[0].detach().clone().requires_grad_())
    target = torch.randn_like(inputs[0])

    def reference(x):
        return torch.sin(x @ left.R()) @ left.R_inv()

    def candidate(x):
        rotation, inverse = polar(right, inverse=True)
        return torch.sin(x @ rotation) @ inverse

    outputs = [checkpoint(function, value, use_reentrant=False)
               for function, value in zip((reference, candidate), inputs)]
    for output in outputs:
        (output * target).sum().backward()
    torch.testing.assert_close(outputs[1], outputs[0], rtol=0, atol=0)
    torch.testing.assert_close(inputs[1].grad, inputs[0].grad, rtol=0, atol=0)
    for expected, actual in zip(left.parameters(), right.parameters()):
        torch.testing.assert_close(actual.grad, expected.grad, rtol=0, atol=0)


@pytest.mark.gpu
@pytest.mark.parametrize("tokens,n,k,bits", [(0, 768, 64, 4), (257, 768, 64, 4),
                                           (4096, 2048, 64, 8), (257, 64, 768, 4)])
def test_fp16_grouped_jagged_projection_preserves_outputs_and_input_gradients(tokens, n, k, bits):
    from twinquant.training.kernels.grouped_qdq import grouped_linear
    from twinquant.training.quantization.reference import symmetric_quant_qdq
    from tests.workers.moe_qdq_probe import error

    torch.manual_seed(126)
    counts = [0, 1, 7, tokens, 0] if tokens else [0] * 5
    ends = torch.tensor(counts, device="cuda", dtype=torch.int32).cumsum(0, dtype=torch.int32)
    inputs = torch.randn(sum(counts), k, device="cuda", dtype=torch.float16)
    if inputs.numel():
        inputs = symmetric_quant_qdq(inputs, bits=bits, group_size=32)
    weights = symmetric_quant_qdq(torch.randn(5, n, k, device="cuda", dtype=torch.float16),
                                  bits=bits, group_size=32)
    target = torch.randn(sum(counts), n, device="cuda", dtype=torch.float16)
    leaves = [part.detach().requires_grad_() for part in inputs.split(counts)]
    expected = torch.cat([torch.nn.functional.linear(value, weight)
                          for value, weight in zip(leaves, weights)])
    expected.backward(target)
    source = inputs.detach().clone().requires_grad_()
    actual = grouped_linear(source, weights, ends)
    actual.backward(target)
    for left, right in ((actual, expected), (source.grad, torch.cat([p.grad for p in leaves]))):
        measure = error(left, right)
        assert measure["relative_l2"] <= 1e-4 and measure["cosine"] >= 0.999999, measure


@pytest.mark.gpu
@pytest.mark.parametrize("checkpointed", [False, True])
@pytest.mark.parametrize("grouped", [False, True])
def test_preparation_graph_preserves_eight_updates_and_unused_experts(checkpointed, grouped):
    from torch.utils.checkpoint import checkpoint
    from tests.helpers import native_moe
    from twinquant.training.modeling import adapt_model, iter_linears, qdq_context, checkpoint_contexts
    from twinquant.training.stages.rotation.distributed import configure_trainables, build_optimizers
    from twinquant.training.kernels.preparation_graph import install, _GRAPHS
    from tests.workers.moe_step_profile import states
    from tests.workers.moe_compare import compare

    _GRAPHS.clear()
    models, optimizers = [], []
    for _ in range(2):
        model = adapt_model(native_moe(depth=1)).cuda().train()
        for _, module in iter_linears(model):
            module.residual_chunk_rows = 32
            module.initialize_scales()
        optimizers.append(build_optimizers(model, configure_trainables(model, "rotate")))
        models.append(model)
    install(models[1])
    if grouped:
        from twinquant.training.moe.qdq_experts import install_grouped_qdq

        install_grouped_qdq(models[1])
    trainables = {name for name, p in models[1].named_parameters() if p.requires_grad}
    frozen = {name: value.detach().cpu().clone() for name, value in models[1].state_dict().items()
              if name not in trainables}
    initial = {name: row["parameter"] for name, row in states(models[0]).items()}
    torch.manual_seed(198)
    for step in range(8):
        inputs = torch.randn(257, 128, dtype=torch.bfloat16, device="cuda")
        indices = torch.tensor([[3, 1], [0, 1], [1, 0]], device="cuda").repeat(86, 1)[:257]
        weights = torch.randn(257, 2, device="cuda", dtype=inputs.dtype).softmax(-1)
        upstream = torch.randn_like(inputs)
        for model, group in zip(models, optimizers):
            model.zero_grad(set_to_none=True)
            cpu_rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
            source = (inputs.float() @ model.R1.weight).to(inputs.dtype)
            with qdq_context(model, factors=True):
                experts = model.model.layers[0].mlp.experts
                output = (checkpoint(experts, source, indices, weights, use_reentrant=False,
                                     context_fn=lambda: checkpoint_contexts(model)) if checkpointed
                          else experts(source, indices, weights))
                factors = torch.stack([m.factor_loss for _, m in iter_linears(model) if m.factor_loss is not None]).mean()
                ((output * upstream).mean() + 0.01 * factors).backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            for optimizer in group:
                optimizer.step()
            torch.testing.assert_close(torch.get_rng_state(), cpu_rng, rtol=0, atol=0)
            torch.testing.assert_close(torch.cuda.get_rng_state(), cuda_rng, rtol=0, atol=0)
        result = compare(states(models[0]), states(models[1]), initial)
        assert result["passed"], (step, result["failure_count"], result["failures"][:3])
        assert all(p.grad is None for name, p in models[1].named_parameters() if ".experts.2." in name)
    assert _GRAPHS
    for name, value in models[1].state_dict().items():
        if name in frozen:
            torch.testing.assert_close(value.cpu(), frozen[name], rtol=0, atol=0)


@pytest.mark.gpu
@pytest.mark.parametrize("devices", [1, 2])
@pytest.mark.parametrize("candidate_backend", ["fused_grouped", "prepared_qat", "checked_qat", "activation_qat", "optimized"])
def test_grouped_qat_preserves_eight_full_loss_updates_and_validation(strict_cuda_execution, devices, candidate_backend):
    if torch.cuda.device_count() < devices:
        pytest.skip("Requested CUDA topology is unavailable")
    from contextlib import ExitStack
    from tests.helpers import effective, window_blocks, WindowTargets
    from tests.workers.moe_step_profile import install_candidate, states
    from tests.workers.moe_compare import compare
    from tests.workers.moe_qdq_probe import error
    from twinquant.training.modeling.cache import frozen_training_cache
    from twinquant.training.modeling import qdq_context
    from twinquant.training.stages.qat.runner import train_step, sample_order, measure
    from twinquant.training.stages.runtime import place_model
    from twinquant.training.stages.qat import (TransformTrainingConfig, attach_transforms,
        configure_window, build_optimizer, capture_prefix, advance_prefix)

    config = TransformTrainingConfig(window_size=1, accumulation=2, kl_weight=0.1,
                                     temperature=1, teacher_mode="full")
    blocks = window_blocks(length=129)
    teacher, order = WindowTargets(blocks), sample_order(blocks, 18)
    models, parameters, optimizers, prefixes = [], [], [], []
    for backend in ("reference", candidate_backend):
        model = effective(depth=3, family="qwen3_moe")
        place_model(model, [f"cuda:{index}" for index in range(devices)])
        install_candidate(model, backend)
        attach_transforms(model)
        params = configure_window(model, "qsd", 0, config)
        models.append(model.train())
        parameters.append(params)
        optimizers.append(build_optimizer(params, config))
        prefixes.append([capture_prefix(model, block, 0) for block in blocks])
    initial = {name: row["parameter"] for name, row in states(models[0]).items()}
    frozen = {name: value.detach().cpu().clone() for name, value in models[1].state_dict().items()
              if name not in initial}
    with ExitStack() as stack:
        for model in models:
            stack.enter_context(qdq_context(model))
            stack.enter_context(frozen_training_cache(model))
        for step in range(1, 9):
            previous = [{name: row["parameter"] for name, row in states(model).items()}
                        for model in models]
            values = []
            for index, model in enumerate(models):
                cpu_rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state_all()
                values.append(train_step(model, parameters[index], optimizers[index], blocks,
                    prefixes[index], teacher, 0, step, config, order=order, diagnostics=step == 1,
                    moe_backend="reference" if index == 0 else "optimized"))
                torch.testing.assert_close(torch.get_rng_state(), cpu_rng, rtol=0, atol=0)
                for actual, expected in zip(torch.cuda.get_rng_state_all(), cuda_rng):
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            current = [states(model) for model in models]
            result = compare(current[0], current[1], initial)
            assert result["passed"], (step, result["failure_count"], result["failures"][:3])
            for name in initial:
                delta = [current[i][name]["parameter"].double() - previous[i][name].double()
                         for i in range(2)]
                numeric = error(delta[1], delta[0])
                assert numeric["relative_l2"] <= 1e-5 and numeric["cosine"] >= 0.999999, (step, name, numeric)
            for metric in ("ce", "teacher_kl"):
                assert abs(values[0][metric] - values[1][metric]) <= 1e-5
        validation = [measure(model, blocks, lambda: False, prefixes=prefix, config=config)
                      for model, prefix in zip(models, prefixes)]
        torch.testing.assert_close(torch.tensor(validation[1]["block_mean_nll"]),
                                   torch.tensor(validation[0]["block_mean_nll"]), rtol=1e-5, atol=0)
        for model in models:
            model.requires_grad_(False)
        advanced = [advance_prefix(model, prefix[0], 0, 1)["hidden"]
                    for model, prefix in zip(models, prefixes)]
        torch.testing.assert_close(advanced[1], advanced[0], rtol=1e-5, atol=1e-6)
    for name, value in models[1].state_dict().items():
        if name in frozen:
            torch.testing.assert_close(value.cpu(), frozen[name], rtol=0, atol=0)
    if candidate_backend in ("prepared_qat", "checked_qat", "activation_qat", "optimized"):
        from twinquant.training.kernels.effective_preparation_graph import statistics

        assert statistics()["graphs"] > 0


@pytest.mark.gpu
def test_effective_preparation_reports_singular_solve_before_update(strict_cuda_execution):
    from tests.helpers import effective
    from twinquant.training.stages.qat import attach_transforms, configure_window, TransformTrainingConfig
    from twinquant.training.kernels.effective_preparation_graph import prepare, check_errors

    model = effective(depth=1, family="qwen3_moe").cuda()
    attach_transforms(model)
    configure_window(model, "qsd", 0, TransformTrainingConfig())
    model.train()
    module = model.model.layers[0].mlp.experts[0].gate_proj
    scale = module._smooth_ref()()
    assert prepare(module, scale) is not None
    check_errors()
    with torch.no_grad():
        module.R.Q.zero_()
        module._qat_transform.r0.copy_(torch.eye(module.rank, device="cuda"))
        module._qat_transform.r0_inverse.copy_(torch.eye(module.rank, device="cuda"))
    assert prepare(module, scale) is not None
    with pytest.raises(FloatingPointError, match="solve failed"):
        check_errors()
    check_errors()


@pytest.fixture
def strict_cuda_execution():
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
        torch.backends.cuda.matmul.allow_tf32 = tf32


def test_real_pilot_stops_on_changed_update_or_initial_state(tmp_path):
    from types import SimpleNamespace
    from twinquant.artifacts.io import atomic_save
    from tests.workers.moe_step_profile import save_states, states

    model = torch.nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        model.weight.fill_(1)
    model.weight.grad = torch.ones_like(model.weight)
    args = SimpleNamespace(output=tmp_path / "candidate.json", reference=tmp_path / "oracle.json",
                           reference_first=None)
    initial = {"weight": torch.zeros_like(model.weight)}
    atomic_save(tmp_path / "candidate_initial.pt", initial)
    atomic_save(tmp_path / "oracle_initial.pt", initial)
    atomic_save(tmp_path / "oracle.pt", states(model))
    save_states(model, args)
    with torch.no_grad():
        model.weight.add_(0.001)
    with pytest.raises(FloatingPointError, match="numeric gate"):
        save_states(model, args)
    atomic_save(tmp_path / "oracle.pt", states(model))
    atomic_save(tmp_path / "candidate_initial.pt", {"weight": torch.ones_like(model.weight)})
    with pytest.raises(FloatingPointError, match="numeric gate"):
        save_states(model, args)


@pytest.mark.parametrize("rank", ["0", "1"])
def test_pilot_startup_report_has_one_writer_before_distributed_init(tmp_path, monkeypatch, rank):
    from tests.workers.moe_step_profile import write_primary_report

    monkeypatch.setenv("RANK", rank)
    path = tmp_path / "report.json"
    write_primary_report(path, {"status": "running"})
    assert path.exists() == (rank == "0")


@pytest.mark.gpu
def test_rotation_update_graph_bounds_sparse_shape_cache(strict_cuda_execution, monkeypatch):
    from twinquant.training.kernels import rotation_update_graph as graph
    from twinquant.training.moe.rotation import stiefel_update

    monkeypatch.setattr(graph, "_GRAPHS", {i: None for i in range(graph._CAPACITY)})
    unity, gradient, velocity = [torch.randn(3, 64, 64, device="cuda") for _ in range(3)]
    expected = stiefel_update(unity, gradient, velocity.clone(), .5, 1e-4)
    actual = graph.update(unity, gradient, velocity.clone(), .5, 1e-4)
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert len(graph._GRAPHS) == graph._CAPACITY


@pytest.mark.gpu
def test_batched_validity_preserves_nonfinite_and_threshold_decisions(strict_cuda_execution, monkeypatch):
    from twinquant.training.stages.qat.moe_updates import all_finite, checked_conditions

    values = [torch.randn(64, 64, device="cuda").T, torch.empty(0, device="cuda")]
    for number in (float("nan"), float("inf"), -float("inf"), 0., torch.finfo(torch.float32).max):
        for position in (0, 513, 1023):
            case = torch.ones(1024, device="cuda")
            case[position] = number
            expected = all(bool(torch.isfinite(value).all()) for value in [*values, case])
            assert all_finite([*values, case]) == expected
    assert all_finite([])
    original, calls = torch.linalg.cond, []
    def recorded(matrix):
        calls.append(matrix.device.type)
        return original(matrix)
    monkeypatch.setattr(torch.linalg, "cond", recorded)
    for limit in (2., 9.9, 10. - 1e-10, 10., 10. + 1e-10, 10.1, float("inf")):
        matrix = torch.eye(64, dtype=torch.float64, device="cuda")[None]
        matrix[0, -1, -1] = 0. if math.isinf(limit) else 1. / limit
        calls.clear()
        actual = checked_conditions(matrix)
        if abs(limit - 10.) <= 1e-8 or math.isinf(limit):
            assert calls == ["cpu", "cuda"]
        else:
            assert calls == ["cpu"]
        expected = original(matrix).cpu()
        torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-12)
        assert torch.equal(actual <= 10, expected <= 10)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("bits", [4, 8])
def test_fused_activation_preserves_codes_scales_casts_and_ste(strict_cuda_execution, dtype, bits):
    from twinquant.training.kernels.activation_qdq import activation_qdq, launch
    from twinquant.training.quantization.reference import symmetric_quant_reference, symmetric_quant_ste

    for shape, group in (((7, 70), 32), ((4096, 64), -1), ((33, 2048), 128)):
        value = torch.randn(shape, device="cuda", dtype=dtype)
        value[0].zero_()
        value[1].mul_(1e-5)
        value.requires_grad_()
        expected = symmetric_quant_reference(value, bits=bits, group_size=group)
        raw, codes, scales = launch(value, bits, group, False, evidence=True)
        torch.testing.assert_close(raw, expected.dequantized, rtol=0, atol=0)
        torch.testing.assert_close(codes, expected.codes, rtol=0, atol=0)
        torch.testing.assert_close(scales, expected.scales, rtol=0, atol=0)
        actual = activation_qdq(value, bits, group, True)
        oracle = symmetric_quant_ste(value, bits=bits, group_size=group)
        torch.testing.assert_close(actual, oracle, rtol=0, atol=0)
        gradient = torch.randn_like(value)
        actual.backward(gradient)
        torch.testing.assert_close(value.grad, gradient, rtol=0, atol=0)
    values = torch.ones(4, 32, device="cuda", dtype=dtype)
    values[:, 9] = torch.tensor([float("nan"), float("inf"), -float("inf"),
                                torch.finfo(dtype).max], device="cuda", dtype=dtype)
    expected = symmetric_quant_reference(values, bits=bits, group_size=32)
    raw, codes, actual_scales = launch(values, bits, 32, False, evidence=True)
    torch.testing.assert_close(raw, expected.dequantized, rtol=0, atol=0, equal_nan=True)
    torch.testing.assert_close(codes, expected.codes, rtol=0, atol=0)
    torch.testing.assert_close(actual_scales, expected.scales, rtol=0, atol=0, equal_nan=True)
    # Exercise values on code and FP16 scale rounding boundaries in FP32.
    scales = torch.linspace(0.0001, 100, 4096, device="cuda").half().float()
    value = scales[:, None] * torch.tensor([0.5, 1.5, 2.5, -0.5, -1.5, -2.5,
                                           float((1 << (bits - 1)) - 1)], device="cuda")[None]
    for direction in (-float("inf"), float("inf")):
        values = torch.nextafter(value, torch.full_like(value, direction))
        expected = symmetric_quant_reference(values, bits=bits, group_size=-1)
        raw, codes, actual_scales = launch(values, bits, -1, False, evidence=True)
        torch.testing.assert_close(raw, expected.dequantized, rtol=0, atol=0)
        torch.testing.assert_close(codes, expected.codes, rtol=0, atol=0)
        torch.testing.assert_close(actual_scales, expected.scales, rtol=0, atol=0)
    following = torch.nextafter(scales.half(), torch.full_like(scales.half(), float("inf"))).float()
    boundary = ((scales + following) / 2) * ((1 << (bits - 1)) - 1)
    for direction in (-float("inf"), float("inf")):
        maxima = torch.nextafter(boundary, torch.full_like(boundary, direction))
        values = torch.stack((maxima, -maxima, maxima / 3, torch.zeros_like(maxima)), dim=-1)
        expected = symmetric_quant_reference(values, bits=bits, group_size=-1)
        raw, codes, actual_scales = launch(values, bits, -1, False, evidence=True)
        torch.testing.assert_close(raw, expected.dequantized, rtol=0, atol=0)
        torch.testing.assert_close(codes, expected.codes, rtol=0, atol=0)
        torch.testing.assert_close(actual_scales, expected.scales, rtol=0, atol=0)
    if torch.cuda.device_count() > 1:
        value = torch.randn(17, 64, device="cuda:1", dtype=dtype)
        with torch.cuda.device(0):
            actual = activation_qdq(value, bits, 32, True)
        torch.testing.assert_close(actual, symmetric_quant_ste(value, bits=bits, group_size=32), rtol=0, atol=0)


@pytest.mark.gpu
def test_fused_activation_reuses_kernel_for_different_expert_token_counts(strict_cuda_execution):
    from twinquant.training.kernels.activation_qdq import activation_qdq, _quantize
    from twinquant.training.quantization.reference import symmetric_quant_ste

    cache = _quantize.device_caches[torch.cuda.current_device()][0]
    before = len(cache)
    for tokens in (1, 2, 3, 16, 17, 33, 34, 63, 65, 127, 128, 255):
        value = torch.randn(tokens, 64, dtype=torch.bfloat16, device="cuda")
        actual = activation_qdq(value, 4, 32, True)
        expected = symmetric_quant_ste(value, bits=4, group_size=32)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert len(cache) - before <= 1, "Expert token counts must not trigger per-shape compilation"
