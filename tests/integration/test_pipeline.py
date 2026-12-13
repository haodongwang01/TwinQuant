from tests.helpers import effective
from dataclasses import replace
import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM
from twinquant.training.pipeline.config import TrainConfig
from twinquant.training.modeling import qdq_context, training_cache
from twinquant.artifacts.io import load
from twinquant.training.modeling.cache import frozen_training_cache
from twinquant.training.pipeline.manifest import initialize, recipe_settings, artifact_inventory
from twinquant.training.stages.runtime import (
    FullTeacherTargets,
    place_model,
    prepare_full_teacher,
    remove_placement,
)
from twinquant.training.stages.qat import runner as runner
from twinquant.training.stages.qat import (
    attach_transforms,
    configure_window,
    build_optimizer,
    capture_prefix,
    transform_state,
    TransformTrainingConfig,
    materialize_transforms,
)


from tests.helpers import window_blocks as blocks, WindowTargets as Targets, window_config as config


def test_teacher_hidden_cache_reconstructs_native_full_distribution(tmp_path):
    torch.manual_seed(5)
    cfg = Qwen3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        tie_word_embeddings=True,
        attention_dropout=0,
    )
    cfg._attn_implementation = "sdpa"
    teacher = Qwen3ForCausalLM(cfg).bfloat16().eval().requires_grad_(False)
    rows = blocks()
    result = prepare_full_teacher(teacher, rows, tmp_path, {"source": "raw"})
    cached = FullTeacherTargets(tmp_path)
    assert result["logits_exact"]
    with torch.no_grad():
        for i, block in enumerate(rows):
            expected = teacher(torch.tensor([block["input_ids"]]), use_cache=False).logits
            torch.testing.assert_close(cached.target(block, i, "cpu"), expected, rtol=0, atol=0)
    bad = {**rows[0], "input_ids": [9] * len(rows[0]["input_ids"])}
    with pytest.raises(ValueError, match="identity"):
        cached.target(bad, 0, "cpu")
    assert load(tmp_path / "00000.pt")["hidden"].shape[-1] == 64


def test_new_directory_and_explicit_resume_do_not_need_any_previous_run(tmp_path):
    cfg = Qwen3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
    )
    source = tmp_path / "original-model"
    Qwen3ForCausalLM(cfg).save_pretrained(source)
    wiki, long = tmp_path / "wiki", tmp_path / "long.jsonl"
    wiki.mkdir()
    (wiki / "data.txt").write_text("original corpus")
    long.write_text("{}\n")
    settings = TrainConfig(
        model_path=source,
        output_root=tmp_path / "new-run",
        strategy="ce_kd",
        smooth_dataset=wiki,
        longalign_path=long,
        gpus="0",
    )
    root, spec = initialize(settings)
    assert not any("incumbent" in k or "source_run" in k for k in spec)
    assert spec["settings"]["training"]["teacher_mode"] == "full"
    with pytest.raises(ValueError, match="not empty"):
        initialize(settings)
    assert initialize(replace(settings, resume_run=True)) == (root, spec)
    with pytest.raises(ValueError, match="identity"):
        initialize(replace(settings, resume_run=True, seed=1))
    inventory = artifact_inventory(root, ["pipeline.json"])
    (root / "pipeline.json").write_text("{}")
    assert artifact_inventory(root, ["pipeline.json"]) != inventory


def test_best_recipe_and_smoke_are_distinct_and_have_no_choice_generation():
    _, full = recipe_settings(TrainConfig(strategy="ce_kd"))
    _, smoke = recipe_settings(TrainConfig(strategy="ce_kd", phase="smoke"))
    assert (full["rotation_steps"], full["train_blocks"], full["block_length"]) == (120, 128, 3840)
    assert (
        full["training"]["ce_weight"],
        full["training"]["kl_weight"],
        full["training"]["temperature"],
    ) == (1.0, 0.1, 1.0)
    assert full["rank_training"]["q_only_steps"] == 96
    assert smoke["rotation_steps"] == smoke["training"]["steps"] == 1


def test_pipeline_rejects_nested_torchrun_before_loading_a_model(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "2")
    with pytest.raises(ValueError, match="starts distributed rotation internally"):
        initialize(TrainConfig(strategy="ce_kd"))


@pytest.mark.parametrize('backend', ['chunked', 'full'])
@pytest.mark.parametrize('devices', [None, pytest.param(('cuda:0',), marks=pytest.mark.gpu)])
@pytest.mark.parametrize('family,moe_backend', [('qwen3', 'reference'), ('qwen3_moe', 'reference'), ('qwen3_moe', 'optimized')])
def test_window_interruption_resumes_exact_updates(tmp_path, monkeypatch, backend, devices, family, moe_backend):
    if devices and torch.cuda.device_count() < len(devices):
        pytest.skip('requires the requested CUDA devices')
    from twinquant.training.stages.telemetry import ExecutionOptions

    execution = ExecutionOptions(moe_backend=moe_backend, frozen_gemm=backend)
    rows, valid = blocks(), blocks(4, 20)
    teacher, cfg = Targets(rows), replace(config(), frozen_gemm=backend)
    model = effective(2, family)
    if devices:
        place_model(model, devices)
    attach_transforms(model)
    expected = runner.fit_windows(
        model, rows, valid, teacher, cfg, tmp_path / "reference", {"run": "tiny", "backend": moe_backend}, execution=execution
    )
    expected_state = transform_state(model)
    interrupted = effective(2, family)
    if devices:
        place_model(interrupted, devices)
    attach_transforms(interrupted)
    original = runner.train_step
    count = 0

    def step(*args, **kwargs):
        nonlocal count
        value = original(*args, **kwargs)
        count += 1
        return value

    monkeypatch.setattr(runner, "train_step", step)
    with pytest.raises(InterruptedError):
        runner.fit_windows(
            interrupted,
            rows,
            valid,
            teacher,
            cfg,
            tmp_path / "resume",
            {"run": "tiny", "backend": moe_backend},
            stop=lambda: count >= 1,
            execution=execution,
        )
    restored = effective(2, family)
    if devices:
        place_model(restored, devices)
    attach_transforms(restored)
    actual = runner.fit_windows(
        restored, rows, valid, teacher, cfg, tmp_path / "resume", {"run": "tiny", "backend": moe_backend}, execution=execution
    )
    assert actual["status"] == expected["status"] == "complete"
    for name, value in transform_state(restored).items():
        torch.testing.assert_close(value, expected_state[name], rtol=0, atol=0)


@pytest.mark.gpu
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA devices")
@pytest.mark.parametrize("family", ["qwen3", "llama"])
def test_two_device_logits_gradients_update_and_materialization_match_one_device(family):
    rows, cfg = blocks(), replace(config(), window_size=2)
    models = [effective(2, family), effective(2, family)]
    teacher = Targets(rows)
    outputs, gradients, states = [], [], []
    for model, devices in zip(models, [("cuda:0",), ("cuda:0", "cuda:1")]):
        place_model(model, devices)
        with torch.no_grad(), qdq_context(model), training_cache(model, dense=True):
            before = runner.logit_probe(model, rows[0]["input_ids"]).cpu()
        attach_transforms(model)
        params = configure_window(model, "qsd", 0, cfg)
        optimizer = build_optimizer(params, cfg)
        model.train()
        with qdq_context(model), frozen_training_cache(model):
            prefixes = [capture_prefix(model, b, 0) for b in rows]
            with torch.no_grad():
                outputs.append(runner.suffix_logits(model, prefixes[0], 0).cpu())
            torch.testing.assert_close(outputs[-1], before, rtol=0, atol=0)
            runner.train_step(
                model, params, optimizer, rows, prefixes, teacher, 0, 1, cfg, diagnostics=True
            )
            gradients.append({n: p.grad.cpu().clone() for n, p in params.items()})
            states.append(transform_state(model))
            model.requires_grad_(False)
            expected = runner.logit_probe(model, rows[0]["input_ids"]).cpu()
        materialize_transforms(model)
        with qdq_context(model), training_cache(model, dense=True):
            actual = runner.logit_probe(model, rows[0]["input_ids"]).cpu()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        remove_placement(model)
        model.cpu()
    torch.testing.assert_close(outputs[0], outputs[1], rtol=0, atol=0)
    for name in gradients[0]:
        torch.testing.assert_close(gradients[0][name], gradients[1][name], rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(states[0][name], states[1][name], rtol=1e-5, atol=1e-6)


@pytest.mark.gpu
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA devices")
@pytest.mark.parametrize("family", ["qwen3", "llama"])
def test_cached_prefix_on_second_device_matches_native_forward(family):
    model = effective(2, family)
    place_model(model, ("cuda:0", "cuda:1"))
    attach_transforms(model)
    configure_window(model, "qsd", 1, config())
    model.train()
    block = blocks()[0]
    with torch.no_grad(), qdq_context(model), frozen_training_cache(model):
        prefix = capture_prefix(model, block, 1)
        assert prefix["hidden"].device == torch.device("cuda:1")
        expected = runner.logit_probe(model, block["input_ids"])
        actual = runner.suffix_logits(model, prefix, 1)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.gpu
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA devices")
@pytest.mark.parametrize("family", ["qwen3", "llama", "qwen3_moe"])
def test_fresh_two_device_qat_saves_exportable_weights_without_resume_state(tmp_path, family):
    rows, valid = blocks(), blocks(4, 20)
    model = effective(2, family)
    place_model(model, ("cuda:0", "cuda:1"))
    attach_transforms(model)
    result = runner.fit_windows(model, rows, valid, Targets(rows), config(),
                                tmp_path / "qat", {"run": family})
    assert result["status"] == "complete"
    payload = load(tmp_path / "qat/training.pt")
    assert payload["training_devices"] == 2
    assert payload["optimizer"] is payload["rng"] is None
    restored = effective(2, family)
    place_model(restored, ("cuda:0", "cuda:1"))
    attach_transforms(restored)
    runner.load_training(tmp_path / "qat/training.pt", restored, {"run": family})
    for name, value in transform_state(model).items():
        torch.testing.assert_close(transform_state(restored)[name], value, rtol=0, atol=0)
    with pytest.raises(ValueError, match="Dual-GPU"):
        runner.fit_windows(restored, rows, valid, Targets(rows), config(),
                           tmp_path / "qat", {"run": family})
