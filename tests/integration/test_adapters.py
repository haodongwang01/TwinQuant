from twinquant.training.modeling import adapt_model
import copy
from dataclasses import replace
import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM
from twinquant.adapters import get_adapter, resolve_adapter
from twinquant.training.pipeline.config import TrainConfig
from twinquant.training.pipeline.options import PipelineOptions
from twinquant.training.modeling import qdq_context, training_cache
from twinquant.training.stages.rotation.runner import initialize_scales, anchor_loss
from twinquant.training.artifacts.prepared import save_prepared
from twinquant.data.recipe import DataRecipe
from twinquant.artifacts.io import atomic_json, load
from twinquant.training.stages.data import fingerprint, prepare_teacher
from twinquant.training.stages.rotation.distributed import configure_trainables
from twinquant.training.stages.rotation.checkpoint import save_checkpoint
from twinquant.training.stages.gptq.calibrate import initialize_gptq
from twinquant.training.stages.gptq.rank_training import RankTrainingConfig
from twinquant.training.artifacts.prepared import load_prepared
from twinquant.training.stages.rotation.checkpoint import load_checkpoint
from twinquant.training.stages.runtime import prepare_full_teacher, FullTeacherTargets
from twinquant.training.modeling.cache import frozen_training_cache
from twinquant.training.stages.qat import (
    attach_transforms,
    configure_window,
    build_optimizer,
    capture_prefix,
    suffix_logits,
    materialize_transforms,
    TransformTrainingConfig,
)
from twinquant.training.stages.qat.runner import train_step, logit_probe


def native(dtype=torch.float32):
    torch.manual_seed(53)
    cfg = LlamaConfig(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        tie_word_embeddings=False,
    )
    cfg._attn_implementation = "sdpa"
    model = LlamaForCausalLM(cfg).to(dtype).eval()
    # Match from_pretrained: RoPE frequencies remain FP32 even for BF16 weights.
    get_adapter("llama").restore_buffers(model)
    return model


def blocks():
    return [
        dict(
            input_ids=list(range(i, i + 16)),
            labels=list(range(i, i + 16)),
            source="longalign" if i == 3 else "wikitext",
        )
        for i in range(4)
    ]


def test_llama_identity_decomposition_keeps_native_logits():
    teacher = native()
    model = adapt_model(copy.deepcopy(teacher))
    ids = torch.arange(16)[None]
    with torch.no_grad(), qdq_context(model, identity=True):
        torch.testing.assert_close(model(ids).logits, teacher(ids).logits, rtol=2e-5, atol=2e-5)
    assert resolve_adapter(model.config).layout(model.config).head_dim == 32


@pytest.mark.parametrize("group_size", [32, 64])
def test_llama_gptq_training_teacher_cache_and_checkpoint_roundtrip(tmp_path, group_size):
    teacher = native(torch.bfloat16).requires_grad_(False)
    raw = tmp_path / "raw"
    teacher.save_pretrained(raw)
    rows = blocks()
    assert prepare_full_teacher(teacher, rows, tmp_path / "teacher", {"test": "llama"})[
        "logits_exact"
    ]
    targets = FullTeacherTargets(tmp_path / "teacher")
    model = adapt_model(teacher, group_size=group_size)
    initialize_scales(model, torch.device("cpu"))
    configure_trainables(model, "frozen")
    local = RankTrainingConfig(
        steps=2,
        q_only_steps=1,
        train_blocks=3,
        validation_blocks=1,
        batch_tokens=16,
        validation_tokens=16,
        interval=1,
    )
    report = initialize_gptq(
        model,
        rows,
        "cpu",
        damp=0.02,
        block_size=16,
        effective=True,
        rank_training=local,
        output_refit=True,
    )
    assert len(report["parts"]) == 42
    configure_trainables(model, "frozen")
    with torch.no_grad(), qdq_context(model), training_cache(model, dense=True):
        before = logit_probe(model, rows[0]["input_ids"])
    attach_transforms(model)
    cfg = TransformTrainingConfig(
        window_size=1,
        steps=2,
        interval=1,
        ce_weight=1.0,
        kl_weight=0.1,
        teacher_mode="full",
        temperature=1.0,
    )
    params = configure_window(model, "qsd", 0, cfg)
    original = {name: p.detach().clone() for name, p in params.items()}
    optimizer = build_optimizer(params, cfg)
    model.train()
    with qdq_context(model), frozen_training_cache(model):
        prefixes = [capture_prefix(model, b, 0) for b in rows]
        with torch.no_grad():
            torch.testing.assert_close(suffix_logits(model, prefixes[0], 0), before, rtol=0, atol=0)
        train_step(model, params, optimizer, rows, prefixes, targets, 0, 1, cfg)
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params.values())
        assert any(not torch.equal(p, original[n]) for n, p in params.items())
        model.eval().requires_grad_(False)
        expected = logit_probe(model, rows[0]["input_ids"])
    materialize_transforms(model)
    with torch.no_grad(), qdq_context(model), training_cache(model, dense=True):
        torch.testing.assert_close(
            logit_probe(model, rows[0]["input_ids"]), expected, rtol=0, atol=0
        )
    run = tmp_path / "run"
    save_prepared(model, run / "prepared")
    config = TrainConfig(
        group_size=group_size, model_path=raw, smooth_dataset=tmp_path / "unused", longalign_path=tmp_path / "long.jsonl"
    )
    _, identity = fingerprint(config, DataRecipe())
    identity["weight_coordinates"] = "effective"
    from twinquant.training.pipeline.manifest import digest

    digest_value = digest(identity)
    atomic_json(run / "prepared/manifest.json", {"identity": identity, "fingerprint": digest_value})
    checkpoint = run / "checkpoints/trained"
    save_checkpoint(
        checkpoint,
        model,
        [],
        {"fingerprint": digest_value, "trained_layers": [], "weight_coordinates": "effective"},
    )
    loaded = load_prepared(run / "prepared", 8, group_size=group_size).eval()
    configure_trainables(loaded, "frozen")
    load_checkpoint(checkpoint, loaded, fingerprint=digest_value)
    assert torch.isfinite(loaded.model.rotary_emb.inv_freq).all()
    with torch.no_grad(), qdq_context(loaded), training_cache(loaded, dense=True):
        torch.testing.assert_close(logit_probe(loaded, rows[0]["input_ids"]), expected, rtol=0, atol=0)


def test_rotation_uses_configured_temperature_length_losses_and_learning_rates(tmp_path):
    from types import SimpleNamespace

    teacher = native(torch.bfloat16).requires_grad_(False)
    data = {"splits": SimpleNamespace(train=SimpleNamespace(blocks=blocks())), "choices": {}}
    options = replace(
        PipelineOptions.preset("smoke"),
        rotation_length=8,
        rotation_temperature=1.5,
        rotation_teacher_topk=12,
        rotation_ce_weight=0.7,
        rotation_kd_weight=0.3,
        rotation_hidden_weight=0.2,
        rotation_factor_weight=0.4,
        rotation_global_lr=0.003,
        rotation_q_lr=0.004,
        rotation_s_lr=0.005,
        rotation_alpha_lr=0.006,
    )
    prepare_teacher(
        teacher,
        data,
        tmp_path,
        "cpu",
        indices=[0],
        temperature=options.rotation_temperature,
        topk=options.rotation_teacher_topk,
        length=options.rotation_length,
    )
    record = load(tmp_path / "anchors/00000.pt")
    assert record["logp"].shape == (1, 7, 12)
    model = adapt_model(teacher)
    initialize_scales(model, torch.device("cpu"))
    rates = configure_trainables(model, "rotate", rotation_options=options)
    assert rates["R1.weight"] == 0.003
    assert rates["model.layers.0.self_attn.q_proj.R.Q"] == 0.004
    assert rates["model.layers.0.self_attn.q_proj.R.A"] == 0.005
    assert rates["model.layers.0.self_attn.q_proj.R.log_alpha"] == 0.006
    stats = {}
    model.train()
    with qdq_context(model, factors=True):
        loss = anchor_loss(
            model, blocks()[0], record, "cpu", (0, 1), options=options, statistics=stats
        )
        loss.backward()
    assert float(loss.detach()) == pytest.approx(
        0.7 * stats["ce"]
        + 0.3 * stats["teacher_kl"]
        + 0.2 * stats["hidden_nmse"]
        + 0.4 * stats["factor_loss"],
        rel=1e-6,
    )
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in model.parameters()
        if p.requires_grad
    )
