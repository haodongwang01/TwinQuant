"""Equivalence and cache-boundary coverage for accelerated window training."""

import itertools
import json

import pytest
import torch

from tests.helpers import effective
from tests.helpers import (
    window_blocks as blocks,
    window_config as config,
    WindowTargets as Targets,
)
from twinquant.training.stages.qat import runner
from twinquant.training.modeling.cache import frozen_training_cache, configure_training_gemm
from twinquant.training.modeling import qdq_context, iter_linears
from twinquant.training.stages.telemetry import ExecutionOptions
from twinquant.training.stages.qat import (
    advance_prefix,
    attach_transforms,
    capture_prefix,
    configure_window,
    transform_state,
)


@pytest.mark.parametrize("accept", [False, True])
@pytest.mark.parametrize("family", ["qwen3", "qwen3_moe"])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_incremental_windows_match_reference_and_resume(tmp_path, monkeypatch, accept, family, device):
    rows, valid, cfg = blocks(), blocks(4, 20), config()
    teacher = Targets(rows)
    monkeypatch.setattr(runner, "qualifying_validation", lambda *a: accept)
    states, summaries = [], []
    for name, execution in (
        ("reference", ExecutionOptions(False, False)),
        ("cached", ExecutionOptions()),
    ):
        scores = itertools.count()
        monkeypatch.setattr(runner, "validation_score", lambda *a: next(scores))
        model = effective(3, family).to(device)
        attach_transforms(model)
        summary = runner.fit_windows(
            model,
            rows,
            valid,
            teacher,
            cfg,
            tmp_path / name,
            {"test": "cache"},
            execution=execution,
        )
        states.append(transform_state(model))
        summaries.append(summary)
        timing = json.loads((tmp_path / "performance" / f"{name}.json").read_text())
        assert timing["status"] == "complete"
        assert timing["counts"]["prefix_sample_layers"] == (
            24 if name == "reference" else 16
        )
        assert timing["counts"].get("reused_baselines", 0) == (
            2 if name == "cached" and family == "qwen3_moe" else 0
        )
    for name in states[0]:
        torch.testing.assert_close(states[0][name], states[1][name], rtol=0, atol=0)
    for a, b in zip(summaries[0]["windows"], summaries[1]["windows"]):
        assert a["accepted"] == b["accepted"] == accept
        assert a["best"] == b["best"]
        assert a["validation"] == b["validation"]


def test_validation_cache_invalidates_and_training_still_differentiates():
    model = effective(2)
    attach_transforms(model)
    configure_window(model, "qsd", 0, config())
    model.train()
    module = model.model.layers[0].mlp.gate_proj
    x = torch.randn(1, 7, module.in_features).bfloat16()
    with qdq_context(model), frozen_training_cache(model):
        with torch.no_grad():
            module(x)
            module(x)
            cache = module._training_weight_cache
            assert cache.builds == 1 and cache.hits == 1
            module.R.A.add_(0.001)
            actual = module(x)
            assert cache.builds == 2
            module._training_weight_cache = None
            reference = module(x)
            module._training_weight_cache = cache
            assert torch.equal(reference, actual)
        module(x.requires_grad_()).float().sum().backward()
        assert cache.key is None and module.R.A.grad is not None


def test_full_gemm_is_only_enabled_after_the_active_window():
    model = effective(3)
    attach_transforms(model)
    configure_window(model, "qsd", 1, config())
    model.train()
    with qdq_context(model), frozen_training_cache(model):
        configure_training_gemm(model, 2, "full")
        for i, layer in enumerate(model.model.layers):
            assert all(
                m._training_weight_cache.full_training_gemm == (i == 2)
                for _, m in iter_linears(layer)
            )
        m = model.model.layers[2].mlp.gate_proj
        x = torch.randn(1, 7, m.in_features).bfloat16()
        with torch.no_grad():
            a = m(x)
            m._training_weight_cache.full_training_gemm = False
            assert torch.equal(a, m(x))


def test_chunked_recipe_keeps_legacy_identity():
    from twinquant.training.pipeline.config import TrainConfig
    from twinquant.training.pipeline.manifest import recipe_settings

    _, old = recipe_settings(TrainConfig())
    _, fast = recipe_settings(TrainConfig(qat_frozen_gemm="full"))
    assert "frozen_gemm" not in old["training"]
    assert fast["training"].pop("frozen_gemm") == "full"
    assert old == fast


def test_timer_retains_interrupted_work_without_double_counting(tmp_path, monkeypatch):
    from twinquant.training.stages import telemetry as performance

    clock = iter((10.0, 12.0, 13.0, 20.0, 24.0, 25.0))
    monkeypatch.setattr(performance.time, "perf_counter", lambda: next(clock))
    path = tmp_path / "timing.json"
    timer = performance.TrainingTimer(path)
    timer.counts["prefix_sample_layers"] = 8
    timer.write("running", cache_builds=4)
    timer.write("interrupted", cache_builds=6)
    resumed = performance.TrainingTimer(path)
    assert resumed.counts["prefix_sample_layers"] == 8
    resumed.write("running", cache_builds=2)
    resumed.write("complete", cache_builds=3)
    result = json.loads(path.read_text())
    assert result["wall_seconds"] == 8
    assert result["cache_builds"] == 9
    assert result["attempt"] == 2


@pytest.mark.gpu
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA devices")
def test_incremental_prefix_crosses_device_boundary_exactly():
    from twinquant.training.stages.runtime import place_model

    model = effective(4)
    place_model(model, ["cuda:0", "cuda:1"])
    attach_transforms(model)
    model.train()
    row = blocks()[0]
    with qdq_context(model), frozen_training_cache(model):
        configure_window(model, "qsd", 0, config())
        prefix = capture_prefix(model, row, 0)
        for end in (1, 2, 3):
            configure_window(model, "qsd", end, config())
            prefix = advance_prefix(model, prefix, end - 1, end)
            reference = capture_prefix(model, row, end)
            assert torch.equal(prefix["hidden"], reference["hidden"])
            assert prefix["hidden"].device == reference["hidden"].device


@pytest.mark.gpu
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA devices")
@torch.no_grad()
def test_two_device_integer_session_matches_single_device():
    from types import SimpleNamespace
    from tests.helpers import deployment_model, tokenizer
    from twinquant.evaluation.session import EvaluationSession
    from twinquant.evaluation.parallel import place_evaluation_model

    args = SimpleNamespace(
        device="cuda:0",
        dtype="bfloat16",
        batch_size=1,
        max_length=64,
        scoring="streamed",
        backend="int4_cuda",
    )
    values = []
    for devices in (["cuda:0"], ["cuda:0", "cuda:1"]):
        model = deployment_model(depth=2).cuda()
        if len(devices) == 2:
            place_evaluation_model(model, devices)
        with EvaluationSession() as session:
            tok = tokenizer()
            session.bind(tuple(devices), model, tok)
            lm = session.get_lm(args, model, tok)
            values.append(
                lm._loglikelihood_tokens(
                    [("probe", [8, 9, 10], [11, 12])], disable_tqdm=True
                )
            )
            if len(devices) == 2:
                assert (
                    model.model.layers[-1].self_attn.q_proj.e_qweight.device.index == 1
                )
                assert (
                    lm._model_call(torch.tensor([[8, 9]], device="cuda:0")).device.index
                    == 1
                )
    assert values[0] == values[1]
