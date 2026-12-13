from tests.helpers import effective
import pytest
import torch
from torch.nn import functional as F
from twinquant.training.modeling import iter_linears, qdq_context, training_cache
from twinquant.training.stages.rotation.distributed import configure_trainables
from twinquant.training.stages.rotation.checkpoint import save_checkpoint
from twinquant.training.modeling.cache import frozen_training_cache
from twinquant.training.artifacts.prepared import save_prepared, load_prepared
from twinquant.training.stages.qat import (
    attach_transforms,
    configure_window,
    transform_state,
    restore_transforms,
    TransformTrainingConfig,
    shifted_loss,
    teacher_record,
    capture_prefix,
    suffix_logits,
    materialize_transforms,
    build_optimizer,
    update_transforms,
    qualifying_validation,
    validate_transforms,
)


@pytest.mark.parametrize("length", [17, 64])
def test_zero_step_exact_and_float_invariant(length):
    model = effective(1)
    ids = torch.arange(length)[None] % 128
    with torch.no_grad(), qdq_context(model):
        before = model(ids).logits
    attach_transforms(model)
    with torch.no_grad(), qdq_context(model):
        assert torch.equal(before, model(ids).logits)
    for _, m in iter_linears(model):
        if m.packed_weight_bits != 4:
            continue
        with torch.no_grad():
            x = torch.randn(8, m.in_features)
            d0 = m._smooth_ref()()
            a, b = m.factors(d0)
            ref = F.linear(F.linear(x / d0, b), a) + F.linear(
                x / d0, m.residual_rows(0, m.out_features, d0)
            )
            m.R.A.add_(torch.tril(torch.randn_like(m.R.A)) * 0.02)
            m._smooth_ref().log_delta.add_(0.05 * torch.randn_like(m._smooth_ref().log_delta))
            d = m._smooth_ref()()
            a, b = m.factors(d)
            actual = F.linear(F.linear(x / d, b), a) + F.linear(
                x / d, m.residual_rows(0, m.out_features, d)
            )
            assert float((actual - ref).norm() / ref.norm()) < 1e-5


@pytest.mark.parametrize("arm", ["d_only", "qsd"])
def test_frozen_suffix_gradients_cache_parity_and_whitelist(arm):
    model = effective()
    source = {n: p.detach().clone() for n, p in model.named_parameters()}
    attach_transforms(model)
    config = TransformTrainingConfig(window_size=1, steps=2)
    params = configure_window(model, arm, 0, config)
    model.train()
    block = {"input_ids": list(range(8, 27))}
    labels = torch.tensor([block["input_ids"]])
    target = teacher_record(torch.randn(1, len(block["input_ids"]), 128))

    def forward():
        prefix = capture_prefix(model, block, 0)
        logits = suffix_logits(model, prefix, 0)
        loss, _ = shifted_loss(logits, labels, target)
        loss.backward()
        return logits.detach(), {n: p.grad.clone() for n, p in params.items()}

    with qdq_context(model):
        expected, expected_grad = forward()
        model.zero_grad(set_to_none=True)
        with frozen_training_cache(model):
            actual, actual_grad = forward()
            assert all(
                m._training_weight_cache.key is None
                for _, m in iter_linears(model.model.layers[0])
                if m.packed_weight_bits == 4
            )
            assert all(
                m._training_weight_cache.key is not None for _, m in iter_linears(model.model.layers[1])
            )
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            for name in params:
                assert (
                    torch.isfinite(actual_grad[name]).all() and actual_grad[name].norm() > 0
                ), name
                torch.testing.assert_close(
                    actual_grad[name], expected_grad[name], atol=1e-6, rtol=1e-5
                )
            optimizer = build_optimizer(params, config)
            update_transforms(model, params, optimizer, 1, config)
    for name, p in model.named_parameters():
        if name in source and name not in params:
            assert torch.equal(source[name], p), name
    assert (all(not n.endswith((".Q", ".A", ".log_alpha")) for n in params)) == (arm == "d_only")
    with pytest.raises(ValueError, match="frozen"):
        configure_trainables(model, "global")


def test_prefix_matches_full_logits_rollback_and_export(tmp_path):
    model = effective()
    attach_transforms(model)
    initial = transform_state(model)
    cfg = TransformTrainingConfig(window_size=1)
    params = configure_window(model, "qsd", 1, cfg)
    with torch.no_grad():
        for name, p in params.items():
            if name.endswith(".log_delta"):
                p.add_(torch.randn_like(p) * 0.05)
            elif name.endswith(".A"):
                p.add_(torch.tril(torch.randn_like(p)) * 0.01)
    scales = {
        n: v.clone() for n, v in model.state_dict().items() if "_v12_weight_scale_masters" in n
    }
    block = {"input_ids": list(range(8, 27))}
    model.train()
    with qdq_context(model), frozen_training_cache(model):
        prefix = capture_prefix(model, block, 1)
        with torch.no_grad():
            expected = model(torch.tensor([block["input_ids"]])).logits
            assert torch.equal(expected, suffix_logits(model, prefix, 1))
        with pytest.raises(ValueError, match="Materialize"):
            save_prepared(model, tmp_path)
        with pytest.raises(ValueError, match="snapshot"):
            save_checkpoint(tmp_path, model, [], {})
        changed = transform_state(model)
        restore_transforms(model, initial)
        assert all(m._training_weight_cache.key is None for _, m in iter_linears(model))
        restore_transforms(model, changed)
    layouts = {n: m.factors(m._smooth_ref()() if m._smooth_ref else None)[1].stride()
               for n, m in iter_linears(model) if getattr(m, '_qat_transform', None) is not None}
    materialize_transforms(model)
    assert model.config.preserve_qat_factor_layout
    for name, module in iter_linears(model):
        if name in layouts:
            assert module.L2.stride() == layouts[name]
    save_prepared(model, tmp_path)
    restored = load_prepared(tmp_path, 8).eval()
    for name, module in iter_linears(restored):
        if name in layouts:
            assert module.L2.stride() == layouts[name]
    configure_trainables(restored, "frozen")
    with torch.no_grad(), qdq_context(restored), training_cache(restored, dense=True):
        actual = restored(torch.tensor([block["input_ids"]])).logits
        assert torch.equal(expected, actual)
    assert all(torch.equal(v, restored.state_dict()[n]) for n, v in scales.items())


def test_loss_matches_explicit_bucket_kl_and_ignores_masked_positions():
    torch.manual_seed(7)
    logits = torch.randn(1, 7, 12, requires_grad=True)
    labels = torch.tensor([[0, 2, -100, 4, -100, 3, 1]])
    teacher = torch.randn_like(logits)
    record = teacher_record(teacher, topk=3)
    loss, stats = shifted_loss(logits, labels, record)
    target_prob = (teacher[:, :-1] / 2).softmax(-1)
    student_prob = (logits[:, :-1] / 2).softmax(-1)
    top_p = target_prob.gather(-1, record["indices"])
    top_q = student_prob.gather(-1, record["indices"])
    p = torch.cat([top_p, 1 - top_p.sum(-1, keepdim=True)], -1)
    q = torch.cat([top_q, 1 - top_q.sum(-1, keepdim=True)], -1)
    mask = labels[:, 1:] != -100
    kl = (p * (p.log() - q.log())).sum(-1)[mask].mean() * 4
    ce = F.cross_entropy(logits[:, :-1].reshape(-1, 12), labels[:, 1:].reshape(-1))
    torch.testing.assert_close(loss, 0.5 * ce + kl)
    loss.backward()
    assert not logits.grad[:, :-1][~mask].any()
    assert not logits.grad[:, -1].any()


def test_validation_gate_and_numerical_failure():
    cfg = TransformTrainingConfig()
    before = {"mean_nll": 2.0, "block_mean_nll": [1.0, 3.0]}
    assert qualifying_validation(before, {"mean_nll": 1.99, "block_mean_nll": [0.99, 2.99]}, cfg)
    assert not qualifying_validation(
        before, {"mean_nll": 1.99, "block_mean_nll": [1.04, 2.94]}, cfg
    )
    assert not qualifying_validation(before, {"mean_nll": 2.0, "block_mean_nll": [1.0, 3.0]}, cfg)
    model = effective(1)
    attach_transforms(model)
    configure_window(model, "qsd", 0, cfg)
    with torch.no_grad():
        model.model.layers[0].self_attn.q_proj.R.Q.mul_(2)
    with pytest.raises(FloatingPointError, match="Invalid transform"):
        validate_transforms(model)
