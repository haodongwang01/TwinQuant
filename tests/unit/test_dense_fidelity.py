"""Unit tests for GS64/GS32 dense fidelity upgrades (objective, scales/lowrank QAT, GPTQ, smooth)."""

from __future__ import annotations

import json
import torch
import pytest
from transformers import Qwen3Config, Qwen3ForCausalLM

from twinquant.training.pipeline.cli import resolve_train, train_parser
from twinquant.training.pipeline.config import DENSE_QUALITY_RECIPES, TrainConfig, dense_quality_settings
from twinquant.training.stages.rotation.distributed import configure_trainables
from twinquant.training.stages.gptq.calibrate import initialize_gptq
from twinquant.training.stages.gptq.smooth import calibrate_layer_smooth, enable_o_input_scale
from twinquant.training.modeling import adapt_model, iter_linears, qdq_context
from twinquant.training.pipeline.manifest import recipe_settings
from twinquant.training.quantization.gptq import GPTQ
from twinquant.training.stages.gptq.rank_training import RankTrainingConfig
from twinquant.training.stages.gptq.reconstruction import fold_layer
from twinquant.training.stages.rotation.runner import initialize_scales
from twinquant.training.stages.qat.runner import fit_windows, frozen_tensor_hashes, load_training, sample_order
from twinquant.training.stages.qat import (
    TransformTrainingConfig,
    attach_transforms,
    build_optimizer,
    configure_window,
    lowrank_regularizer,
    materialize_transforms,
    qualifying_validation,
    transform_parameters,
    transform_regularizer,
    update_transforms,
    validation_score,
)
from twinquant.exporting.worker import validate_snapshot


def _tiny_qwen3(*, depth=2, group_size=64, effective=False):
    torch.manual_seed(0)
    cfg = Qwen3Config(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=depth,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        max_position_embeddings=256,
        tie_word_embeddings=False,
    )
    model = Qwen3ForCausalLM(cfg).bfloat16().eval().requires_grad_(False)
    model = adapt_model(model, down_bits=8, rank=64, seed=0, group_size=group_size)
    initialize_scales(model, torch.device("cpu"))
    configure_trainables(model, "frozen")
    if effective:
        for i, layer in enumerate(model.model.layers):
            fold_layer(layer, i)
        model.config.weight_coordinates = "effective"
    return model


def test_dynamic_mse_clipped_gptq_improves_gs64_heavy_tailed_error():
    gen = torch.Generator().manual_seed(42)
    x = torch.randn(256, 128, generator=gen)
    w = torch.randn(64, 128, generator=gen) * 0.1
    # Inject a few strong outliers per GS64 group so absmax wastes precision.
    w[:, 0] = 2.5
    w[:, 64] = -2.5

    g_abs = GPTQ(128, torch.device("cpu"), damp=0.01, block_size=128)
    g_abs.add_batch(x)
    res_abs = g_abs.quantize(w, bits=4, group_size=64, clip_grid=0)

    g_clip = GPTQ(128, torch.device("cpu"), damp=0.01, block_size=128)
    g_clip.add_batch(x)
    res_clip = g_clip.quantize(w, bits=4, group_size=64, clip_grid=16)

    err_abs = ((x @ w.T) - (x @ res_abs.weight.T)).square().mean().item()
    err_clip = ((x @ w.T) - (x @ res_clip.weight.T)).square().mean().item()
    assert res_clip.scales.dtype == torch.float16
    assert torch.isfinite(res_clip.scales).all()
    assert err_clip < err_abs


def test_teacher_kl_selection_rejects_wikitext_overfitting():
    cfg = TransformTrainingConfig(
        ce_weight=0.2,
        kl_weight=1.0,
        temperature=1.0,
        margin_weight=0.1,
        quality_guard=True,
        selection_metric="teacher_kl",
        minimum_kl_gain=1e-4,
        maximum_wikitext_increase=0.02,
        maximum_longalign_increase=0.02,
    )
    baseline = {
        "mean_nll": 2.20,
        "block_mean_nll": [2.1, 2.3],
        "domains": {"wikitext": {"mean_nll": 2.25}, "longalign": {"mean_nll": 2.15}},
        "teacher_kl": 0.220,
        "teacher_margin": 0.150,
    }
    # WikiText NLL dropped, but teacher KL worsened (the exact failure mode in diagnosis.json).
    overfit = {
        "mean_nll": 2.15,
        "block_mean_nll": [2.05, 2.25],
        "domains": {"wikitext": {"mean_nll": 2.10}, "longalign": {"mean_nll": 2.16}},
        "teacher_kl": 0.245,
        "teacher_margin": 0.160,
    }
    assert not qualifying_validation(baseline, overfit, cfg)

    # Teacher KL improved with bounded NLL and margin guard.
    better = {
        "mean_nll": 2.19,
        "block_mean_nll": [2.09, 2.29],
        "domains": {"wikitext": {"mean_nll": 2.26}, "longalign": {"mean_nll": 2.14}},
        "teacher_kl": 0.205,
        "teacher_margin": 0.145,
    }
    assert qualifying_validation(baseline, better, cfg)
    assert validation_score(better, cfg) < validation_score(baseline, cfg)


def test_coadaptive_scales_and_lowrank_qat_step_and_materialization():
    model = _tiny_qwen3(depth=2, group_size=64, effective=True)
    ids = torch.randint(0, 128, (1, 16))
    with torch.no_grad(), qdq_context(model):
        before = model(ids, use_cache=False).logits.clone()

    attach_transforms(model, trainable_scales=True, trainable_lowrank=True)
    with torch.no_grad(), qdq_context(model):
        zero_step = model(ids, use_cache=False).logits.clone()
    torch.testing.assert_close(zero_step, before, rtol=0, atol=0)

    cfg = TransformTrainingConfig(
        steps=4,
        interval=2,
        ce_weight=0.2,
        kl_weight=1.0,
        temperature=1.0,
        margin_weight=0.1,
        trainable_scales=True,
        scale_lr=1e-3,
        trainable_lowrank=True,
        lowrank_lr=1e-3,
        lowrank_regularization=1e-3,
    )
    frozen_before = frozen_tensor_hashes(model)
    params = configure_window(model, "qsd", 0, cfg)
    assert any(k.endswith(".log_scale") for k in params)
    assert any(k.endswith(".L1") for k in params)
    assert any(k.endswith(".L2") for k in params)

    optimizer = build_optimizer(params, cfg)
    with qdq_context(model):
        logits = model(ids, use_cache=False).logits
        loss = (
            logits.float().square().mean()
            + cfg.regularization * transform_regularizer(model)
            + cfg.lowrank_regularization * lowrank_regularizer(model)
        )
    loss.backward()
    for suffix in (".Q", ".log_delta", ".log_scale", ".L1", ".L2"):
        grads = [p.grad for k, p in params.items() if k.endswith(suffix) and p.grad is not None]
        assert grads and any(g.abs().sum() > 0 for g in grads), f"Missing grad for {suffix}"

    update_transforms(model, params, optimizer, 1, cfg)
    # Verify scale masters remain clamped within [0.5x, 2.0x].
    for _, m in iter_linears(model):
        if m.packed_weight_bits < 16:
            for master in m._v12_weight_scale_masters.values():
                mult = master.multiplier()
                assert float(mult.min()) >= 0.5 - 1e-5
                assert float(mult.max()) <= 2.0 + 1e-5

    model.requires_grad_(False).eval()
    assert frozen_tensor_hashes(model) == frozen_before
    with torch.no_grad(), qdq_context(model):
        live = model(ids, use_cache=False).logits.clone()
    materialize_transforms(model)
    with torch.no_grad(), qdq_context(model):
        materialized = model(ids, use_cache=False).logits.clone()
    torch.testing.assert_close(materialized, live, rtol=1e-4, atol=1e-4)


def test_fit_windows_second_pass_teacher_kl_and_snapshot(tmp_path):
    model = _tiny_qwen3(depth=2, group_size=64, effective=True)
    attach_transforms(model, trainable_scales=True, trainable_lowrank=True)
    train = [
        {"input_ids": list(range(i + 1, i + 17)), "labels": list(range(i + 1, i + 17)),
         "source": "wikitext" if i % 2 == 0 else "longalign"}
        for i in range(4)
    ]
    valid = [
        {"input_ids": list(range(i + 20, i + 36)), "labels": list(range(i + 20, i + 36)),
         "source": "wikitext" if i % 2 == 0 else "longalign"}
        for i in range(2)
    ]

    class FakeTeacher:
        def __init__(self, ref_model):
            self.ref_model = ref_model
            self.validation = self
            self.quality_metrics = True

        @torch.no_grad()
        def target(self, block, index, device):
            ids = torch.tensor([block["input_ids"]], device=device)
            return self.ref_model(ids, use_cache=False).logits

    ref = _tiny_qwen3(depth=2, group_size=64, effective=True)
    teacher = FakeTeacher(ref)
    cfg = TransformTrainingConfig(
        window_size=2,
        steps=2,
        interval=1,
        accumulation=1,
        ce_weight=0.2,
        kl_weight=1.0,
        temperature=1.0,
        teacher_mode="full",
        margin_weight=0.1,
        quality_guard=True,
        selection_metric="teacher_kl",
        minimum_kl_gain=0.0,
        maximum_wikitext_increase=0.5,
        maximum_longalign_increase=0.5,
        trainable_scales=True,
        trainable_lowrank=True,
        second_pass_steps=1,
        second_pass_lr_scale=0.5,
    )
    identity = {"config": {"arithmetic": "qdq"}}
    result = fit_windows(model, train, valid, teacher, cfg, tmp_path / "qat", identity, seed=0)
    assert result["status"] == "complete"
    assert len(result["windows"]) == 2  # 1 window * 2 passes
    spec = {
        "layout": {"depth": 2},
        "settings": {"training": {"window_size": 2, "second_pass_steps": 1}},
    }
    payload = load_training(tmp_path / "qat/training.pt", model, identity)
    validate_snapshot(payload, spec, identity)


def test_sample_order_supports_3_to_1_and_1_to_1():
    blocks_31 = [{"source": "wikitext" if i % 4 != 3 else "longalign"} for i in range(16)]
    order_31 = sample_order(blocks_31, seed=0)
    assert len(order_31) == 16 and sorted(order_31) == list(range(16))
    for i in range(0, 16, 4):
        assert [blocks_31[j]["source"] for j in order_31[i : i + 4]] == [
            "wikitext", "wikitext", "wikitext", "longalign"
        ]

    blocks_11 = [{"source": "wikitext" if i % 2 == 0 else "longalign"} for i in range(12)]
    order_11 = sample_order(blocks_11, seed=0)
    assert len(order_11) == 12 and sorted(order_11) == list(range(12))
    for i in range(0, 12, 2):
        assert [blocks_11[j]["source"] for j in order_11[i : i + 2]] == ["wikitext", "longalign"]


def test_pre_gptq_smooth_and_clipped_gptq_cpu_gs64():
    model = _tiny_qwen3(depth=2, group_size=64, effective=False)
    ids = torch.randint(0, 128, (1, 16))
    with torch.no_grad(), qdq_context(model, identity=True):
        native_logits = model(ids, use_cache=False).logits.clone()

    blocks = [{"input_ids": torch.randint(0, 128, (16,)).tolist()} for _ in range(4)]
    local = RankTrainingConfig(
        steps=2, q_only_steps=1, train_blocks=3, validation_blocks=1,
        batch_tokens=16, validation_tokens=16, interval=1,
    )
    report = initialize_gptq(
        model,
        blocks,
        torch.device("cpu"),
        effective=True,
        output_refit=True,
        rank_training=local,
        clip_grid=8,
        pre_gptq_smooth=True,
        smooth_alpha=0.5,
    )
    assert report["clip_grid"] == 8
    assert report["pre_gptq_smooth"] is True
    assert getattr(model.config, "o_input_scale", False) is True
    assert hasattr(model.model.layers[0], "smooth_o")
    assert torch.count_nonzero(model.model.layers[0].smooth_attn.log_delta) > 0
    assert len(report["parts"]) == 2 * 7 * 3


def test_dense_quality_cli_presets_and_baseline_fingerprint_unchanged(tmp_path):
    source = tmp_path / "qwen"
    source.mkdir()
    (source / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3",
                "num_hidden_layers": 36,
                "hidden_size": 4096,
                "intermediate_size": 12288,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "tie_word_embeddings": False,
                "max_position_embeddings": 32768,
            }
        )
    )
    # GS64 defaults to gs64_full automatically when --dense-quality is omitted (auto).
    gs64_default_cfg, gs64_default_summary = resolve_train(
        train_parser().parse_args(["--model-path", str(source), "--gpus", "0", "--group-size", "64"])
    )
    assert gs64_default_cfg.dense_quality == "gs64_full"
    assert gs64_default_summary["dense_quality"] == "gs64_full"

    # GS32 default (and explicit --dense-quality baseline) must not inject any new keys.
    for extra in (["--group-size", "32"], ["--group-size", "64", "--dense-quality", "baseline"]):
        base_cfg, _ = resolve_train(
            train_parser().parse_args(["--model-path", str(source), "--gpus", "0", *extra])
        )
        assert base_cfg.dense_quality == "baseline"
        _, base_settings = recipe_settings(base_cfg)
        assert "dense_quality" not in base_settings
        assert "gptq_enhancements" not in base_settings
        assert "selection_metric" not in base_settings["training"]
        assert "trainable_scales" not in base_settings["training"]

    # Every dense quality preset resolves cleanly for both all and smoke phases.
    for preset in DENSE_QUALITY_RECIPES:
        for phase in ("all", "smoke"):
            cfg, summary = resolve_train(
                train_parser().parse_args(
                    [
                        "--model-path",
                        str(source),
                        "--gpus",
                        "0",
                        "--group-size",
                        "64",
                        "--phase",
                        phase,
                        "--dense-quality",
                        preset,
                    ]
                )
            )
            assert cfg.dense_quality == preset
            assert summary["dense_quality"] == preset
            _, settings = recipe_settings(cfg)
            if preset == "gs64_full":
                assert settings["training"]["selection_metric"] == "teacher_kl"
                assert settings["training"]["trainable_scales"] is True
                assert settings["training"]["trainable_lowrank"] is True
                assert settings["gptq_enhancements"]["clip_grid"] == 16
                assert settings["gptq_enhancements"]["pre_gptq_smooth"] is True
