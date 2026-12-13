"""Deployment parity and independent gradients for integer-forward QAT."""

from dataclasses import replace

import pytest
import torch

from tests.helpers import effective
from twinquant.exporting.convert import export_native_linear
from twinquant.training.kernels.autograd import linear
from twinquant.kernels.runtime import pack_codes
from twinquant.training.modeling.integer import configure_arithmetic
from twinquant.training.modeling import iter_linears, qdq_context, training_cache
from twinquant.training.modeling.cache import frozen_training_cache
from twinquant.training.stages.qat import (
    TransformTrainingConfig,
    attach_transforms,
    configure_window,
    build_optimizer,
    update_transforms,
    materialize_transforms,
)
from twinquant.training.quantization.reference import symmetric_quant_reference


@pytest.mark.gpu
@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("weight_grad", [False, True])
@pytest.mark.parametrize("group_size", [32, 64])
def test_integer_linear_ste_matches_independent_gradient(bits, weight_grad, group_size):
    torch.manual_seed(57)
    x = torch.randn(3, 7, 65, device="cuda", dtype=torch.bfloat16).requires_grad_()
    w = torch.randn(73, 65, device="cuda", dtype=torch.float32).requires_grad_(
        weight_grad
    )
    xr = symmetric_quant_reference(
        x, bits=bits, group_size=group_size, output_dtype=torch.float32
    )
    wr = symmetric_quant_reference(
        w, bits=bits, group_size=group_size, output_dtype=torch.float32
    )
    actual = linear(
        x,
        (pack_codes(xr.codes.reshape(-1, 65), bits, group_size=group_size), xr.scales),
        (pack_codes(wr.codes, bits, group_size=group_size), wr.scales),
        bits=bits, group_size=group_size,
        out_features=73,
        output_dtype=x.dtype,
        weight_proxy=w if weight_grad else None,
    )
    grad = torch.randn_like(actual)
    actual.backward(grad)
    expected_x = (grad.flatten(0, 1).float() @ wr.dequantized).reshape_as(x).to(x.dtype)
    torch.testing.assert_close(x.grad, expected_x, rtol=0, atol=0)
    if weight_grad:
        expected_w = grad.flatten(0, 1).float().T @ xr.dequantized.flatten(0, 1)
        torch.testing.assert_close(w.grad, expected_w, rtol=0, atol=0)


@pytest.mark.gpu
@pytest.mark.parametrize("family", ["qwen3", "llama"])
@pytest.mark.parametrize("group_size", [32, 64])
def test_qat_export_exact_after_updates_and_reload(family, tmp_path, group_size):
    from twinquant.training.artifacts.prepared import save_prepared, load_prepared
    from twinquant.training.stages.rotation.distributed import configure_trainables

    model = effective(depth=1, family=family, group_size=group_size).cuda()
    configure_arithmetic(model, "integer")
    attach_transforms(model)
    cfg = TransformTrainingConfig(window_size=1, steps=2, arithmetic="integer")
    params = configure_window(model, "qsd", 0, cfg)
    optimizer = build_optimizer(params, cfg)
    ids = torch.arange(21, device="cuda").reshape(3, 7) + 10
    model.train()
    for step in range(3):
        model.zero_grad(set_to_none=True)
        with qdq_context(model):
            output = model(ids).logits
            with torch.no_grad():
                for _, module in iter_linears(model):
                    x = torch.randn(
                        3, 7, module.in_features, dtype=torch.bfloat16, device="cuda"
                    )
                    expected = export_native_linear(module)(x)
                    assert torch.equal(module(x), expected)
        if step < 2:
            output.float().square().mean().backward()
            for name, parameter in params.items():
                assert (
                    parameter.grad is not None and torch.isfinite(parameter.grad).all()
                ), name
                assert parameter.grad.norm() > 0, name
            update_transforms(model, params, optimizer, step + 1, cfg)
    expected = output.detach()
    materialize_transforms(model)
    with torch.no_grad():
        assert torch.equal(model(ids).logits, expected)
    save_prepared(model.cpu(), tmp_path)
    restored = load_prepared(tmp_path, 8).cuda().eval().requires_grad_(False)
    configure_trainables(restored, "frozen")
    assert restored.config.qat_arithmetic == "integer"
    assert all(m.qat_arithmetic == "integer" for _, m in iter_linears(restored))
    with torch.no_grad(), training_cache(restored, dense=True):
        assert torch.equal(restored(ids).logits, expected)
    for layer in restored.model.layers:
        for name, module in list(iter_linears(layer)):
            parent, _, leaf = name.rpartition(".")
            setattr(layer.get_submodule(parent), leaf, export_native_linear(module))
    with torch.no_grad():
        assert torch.equal(restored(ids).logits, expected)


@pytest.mark.gpu
@pytest.mark.parametrize("group_size", [32, 64])
def test_integer_frozen_cache_gradients_and_version_invalidation(group_size):
    model = effective(depth=2, group_size=group_size).cuda()
    configure_arithmetic(model, "integer")
    attach_transforms(model)
    config = TransformTrainingConfig(window_size=1, arithmetic="integer")
    params = configure_window(model, "qsd", 0, config)
    ids = torch.arange(14, device="cuda").reshape(1, 14) + 20
    model.train()

    def run():
        model.zero_grad(set_to_none=True)
        logits = model(ids).logits
        logits.float().square().mean().backward()
        return logits.detach(), {name: p.grad.clone() for name, p in params.items()}

    with qdq_context(model):
        expected, gradients = run()
        with frozen_training_cache(model):
            actual, cached_gradients = run()
            assert torch.equal(actual, expected)
            for name in params:
                torch.testing.assert_close(
                    cached_gradients[name], gradients[name], rtol=2e-5, atol=1e-6
                )
            suffix = list(iter_linears(model.model.layers[1]))
            assert all(m._training_weight_cache.integer is not None for _, m in suffix)
            assert all(m._training_weight_cache.e is None for _, m in suffix)
            with torch.no_grad():
                module = suffix[0][1]
                x = torch.randn(
                    7, 13, module.in_features, dtype=torch.bfloat16, device="cuda"
                )
                for target in (
                    module.L1,
                    module._v12_weight_scale_masters["e"].log_scale,
                ):
                    target.add_(0.003)
                    assert torch.equal(module(x), export_native_linear(module)(x))
    assert all(m._training_weight_cache is None for _, m in iter_linears(model))


def test_arithmetic_recipe_is_explicit_and_legacy_identity_stays_unchanged():
    from twinquant.training.pipeline.config import TrainConfig
    from twinquant.training.pipeline.manifest import recipe_settings

    default = TrainConfig()
    _, legacy = recipe_settings(default)
    assert "arithmetic" not in legacy["training"]
    _, integer = recipe_settings(replace(default, qat_arithmetic="integer"))
    assert integer["training"]["arithmetic"] == "integer"
    integer["training"].pop("arithmetic")
    assert integer == legacy
    with pytest.raises(ValueError, match="only applies"):
        replace(default, qat_arithmetic="integer", qat_frozen_gemm="full")


def test_fit_rejects_arithmetic_identity_mismatch_before_training(tmp_path):
    from twinquant.training.stages.qat.runner import fit_windows

    cfg = TransformTrainingConfig(arithmetic="integer")
    with pytest.raises(ValueError, match="identity disagrees"):
        fit_windows(None, [], [], None, cfg, tmp_path, {"config": {}})


def test_training_rejects_deployment_as_a_resume_source(tmp_path):
    from twinquant.training.pipeline.cli import train_parser, resolve_train

    (tmp_path / "twinquant.json").write_text("{}")
    with pytest.raises(ValueError, match="original HF"):
        resolve_train(train_parser().parse_args(["--model-path", str(tmp_path)]))


@pytest.mark.gpu
@pytest.mark.parametrize("family", ["qwen3", "llama"])
@pytest.mark.parametrize("two_devices", [False, True])
@pytest.mark.parametrize("group_size", [32, 64])
def test_integer_window_fit_obeys_resume_policy(tmp_path, family, two_devices, group_size):
    from dataclasses import asdict
    from tests.helpers import window_blocks
    from twinquant.training.stages.qat.runner import fit_windows
    from twinquant.training.stages.qat import transform_state
    from twinquant.training.stages.runtime import place_model

    if two_devices and torch.cuda.device_count() < 2:
        pytest.skip("requires two CUDA devices")
    devices = ("cuda:0", "cuda:1") if two_devices else ("cuda:0",)
    model = place_model(effective(depth=2, family=family, group_size=group_size), devices)
    attach_transforms(model)
    cfg = TransformTrainingConfig(
        window_size=1,
        steps=2,
        interval=1,
        accumulation=1,
        ce_weight=1,
        kl_weight=0,
        arithmetic="integer",
    )
    identity = {"config": asdict(cfg), "source": "tiny_integer_test"}
    train, valid = window_blocks(), window_blocks(length=20)
    result = fit_windows(model, train, valid, None, cfg, tmp_path, identity)
    assert result["status"] == "complete" and len(result["windows"]) == 2
    expected = transform_state(model)
    restored = place_model(effective(depth=2, family=family, group_size=group_size), devices)
    attach_transforms(restored)
    if two_devices:
        from twinquant.training.stages.qat.runner import load_training

        with pytest.raises(ValueError, match="Dual-GPU"):
            fit_windows(restored, train, valid, None, cfg, tmp_path, identity)
        payload = load_training(tmp_path / "training.pt", restored, identity)
        assert payload["training_devices"] == 2
        assert payload["optimizer"] is None and payload["rng"] is None
        assert all(torch.equal(expected[name], value)
                   for name, value in transform_state(restored).items())
        with pytest.raises(ValueError, match="identity"):
            load_training(tmp_path / "training.pt", restored, {**identity, "source": "wrong"})
        return
    again = fit_windows(restored, train, valid, None, cfg, tmp_path, identity)
    assert again["status"] == "complete"
    assert all(
        torch.equal(expected[name], value)
        for name, value in transform_state(restored).items()
    )
    with pytest.raises(ValueError, match="identity"):
        fit_windows(
            restored,
            train,
            valid,
            None,
            replace(cfg, arithmetic="qdq"),
            tmp_path,
            {
                "config": asdict(replace(cfg, arithmetic="qdq")),
                "source": "tiny_integer_test",
            },
        )


@pytest.mark.gpu
@torch.no_grad()
def test_integer_training_cache_rebuilds_after_explicit_clear():
    from twinquant.training.modeling.cache import clear_training_caches

    model = effective(depth=1).cuda().eval()
    configure_arithmetic(model, "integer")
    ids = torch.arange(10, 31, device="cuda").reshape(3, 7)
    expected = model(ids).logits
    with training_cache(model, dense=True):
        assert torch.equal(model(ids).logits, expected)
        modules = [m for _, m in iter_linears(model)]
        assert all(m._training_weight_cache.integer is not None for m in modules)
        clear_training_caches(model)
        assert all(m._training_weight_cache.integer is None for m in modules)
        assert torch.equal(model(ids).logits, expected)
        assert all(m._training_weight_cache.integer is not None for m in modules)
