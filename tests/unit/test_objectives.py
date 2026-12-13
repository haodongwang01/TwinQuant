from dataclasses import replace
import pytest
import torch
from torch.nn import functional as F
from twinquant.training.stages.qat import (
    TransformTrainingConfig,
    loss_components,
    shifted_loss,
    qualifying_validation,
    validation_score,
    teacher_record,
)


@pytest.mark.parametrize("temperature", [1.0, 2.0])
@pytest.mark.parametrize("chunk", [1, 5, 128])
def test_full_kl_and_gradient_match_dense_reference(temperature, chunk):
    torch.manual_seed(4)
    student = torch.randn(2, 9, 13, requires_grad=True)
    teacher = torch.randn_like(student, requires_grad=True)
    labels = torch.randint(0, 13, (2, 9))
    labels[0, 1:4] = -100
    labels[1, 5] = -100
    cfg = replace(objective_config(), temperature=temperature, loss_chunk_tokens=chunk)
    actual, _ = shifted_loss(student, labels, teacher, config=cfg)
    p = (teacher.detach()[:, :-1] / temperature).log_softmax(-1)
    q = (student[:, :-1] / temperature).log_softmax(-1)
    mask = labels[:, 1:] != -100
    ce = F.cross_entropy(student[:, :-1].reshape(-1, 13), labels[:, 1:].reshape(-1))
    kl = (p.exp() * (p - q)).sum(-1)[mask].mean() * temperature**2
    expected = ce + 0.1 * kl
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
    ga = torch.autograd.grad(actual, student, retain_graph=True)[0]
    ge = torch.autograd.grad(expected, student)[0]
    torch.testing.assert_close(ga, ge, atol=1e-7, rtol=1e-5)
    assert not ga[:, :-1][~mask].any()
    assert not ga[:, -1].any()
    assert teacher.grad is None


def test_identical_teacher_zero_kl_and_ce_never_needs_teacher(monkeypatch):
    torch.manual_seed(2)
    student = torch.randn(1, 7, 13, requires_grad=True)
    labels = torch.randint(0, 13, (1, 7))
    cfg = objective_config()
    _, kl = loss_components(student, labels, student.detach(), cfg)
    assert kl.item() == 0.0
    ce_cfg = objective_config(0.0)
    monkeypatch.setattr(
        "transformers.AutoModelForCausalLM.from_pretrained",
        lambda *a, **kw: pytest.fail("CE-only loaded a teacher"),
    )
    loss, stats = shifted_loss(student, labels, object(), config=ce_cfg)
    expected = F.cross_entropy(student[:, :-1].reshape(-1, 13), labels[:, 1:].reshape(-1))
    torch.testing.assert_close(loss, expected)
    assert stats["teacher_kl"] == 0.0
    with pytest.raises(ValueError, match="Full teacher"):
        shifted_loss(student, labels, teacher_record(student), config=cfg)
    with pytest.raises(ValueError, match="no predicting"):
        shifted_loss(student, labels.fill_(-100), None, config=ce_cfg)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"temperature": 0.0},
        {"temperature": float("nan")},
        {"ce_weight": -1},
        {"ce_weight": 0.0, "kl_weight": 0.0},
        {"teacher_mode": "unknown"},
        {"loss_chunk_tokens": 0},
        {"maximum_longalign_increase": -0.1},
    ],
)
def test_invalid_loss_configuration_is_rejected(kwargs):
    with pytest.raises(ValueError):
        TransformTrainingConfig(**kwargs)


def test_domain_selection_cannot_hide_wiki_or_longalign_regression():
    cfg = objective_config(0.0)

    def metrics(wiki=2.0, long=1.0, block=None):
        return {
            "mean_nll": 0.75 * wiki + 0.25 * long,
            "block_mean_nll": block or [wiki, long],
            "domains": {"wikitext": {"mean_nll": wiki}, "longalign": {"mean_nll": long}},
        }

    before = metrics()
    assert qualifying_validation(before, metrics(1.99, 1.005), cfg)
    assert validation_score(metrics(1.99), cfg) == 1.99
    assert not qualifying_validation(before, metrics(2.001, 0.9), cfg)
    assert not qualifying_validation(before, metrics(1.99, 1.011), cfg)
    assert not qualifying_validation(before, metrics(1.9995), cfg)
    assert not qualifying_validation(before, metrics(1.99, block=[1.9, 1.04]), cfg)


def objective_config(kd_weight=0.1):
    return TransformTrainingConfig(
        ce_weight=1.0,
        kl_weight=kd_weight,
        temperature=1.0,
        teacher_mode="full",
        maximum_longalign_increase=0.01,
        minimum_nll_gain=0.001,
    )
