"""Independent objective, checkpoint and baseline-regression contracts."""
from dataclasses import replace

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from twinquant.training.pipeline.recipes import recipe
from twinquant.training.moe.quality import ( token_positions, margin_loss,
                                            router_loss, output_loss, layer_forward,
                                            checkpoint_outputs)
from twinquant.training.stages.qat import TransformTrainingConfig, qualifying_validation


def test_recipes_preserve_update_budget_and_baseline():
    base = TransformTrainingConfig(steps=64, accumulation=2, ce_weight=1, kl_weight=.1, temperature=1)
    assert recipe(base, "baseline") is base
    route = recipe(base, "route")
    assert (route.router_weight, route.moe_output_weight) == (.05, .1)
    margin = recipe(base, "margin")
    assert (margin.kl_weight, margin.temperature, margin.margin_weight) == pytest.approx((.3, 2., .05))
    for name in ("route", "margin", "combined", "route_half", "margin_half", "combined_half"):
        value = recipe(base, name)
        assert (value.steps, value.accumulation, value.window_size) == (64, 2, 4)
    assert recipe(base, "combined_half").moe_output_weight == .05


def test_margin_nll_changes_only_checkpoint_selection():
    base = TransformTrainingConfig(steps=64, accumulation=2)
    guarded = recipe(base, "margin")
    original_selection = recipe(base, "margin_nll")
    assert original_selection == replace(guarded, quality_guard=False)
    assert recipe(base, "margin_t1_nll") == replace(guarded, quality_guard=False, temperature=1.)
    before = {"mean_nll": 2., "block_mean_nll": [2.], "teacher_kl": .1, "teacher_margin": .2}
    after = {**before, "mean_nll": 1.9, "block_mean_nll": [1.9], "teacher_margin": .21}
    assert not qualifying_validation(before, after, guarded)
    assert qualifying_validation(before, after, original_selection)
    assert not qualifying_validation(before, {**after, "mean_nll": 2.1}, original_selection)


def test_top8_margin_is_shift_invariant_and_masks_unlabelled_tokens():
    torch.manual_seed(40)
    teacher = torch.randn(1, 7, 19)
    student = (teacher + 10).requires_grad_()
    labels = torch.tensor([[1, 2, -100, 3, -100, 5, 6]])
    assert margin_loss(student, labels, teacher) < 1e-10
    student = (teacher + torch.randn_like(teacher)).requires_grad_()
    loss = margin_loss(student, labels, teacher)
    loss.backward()
    assert loss > 0
    assert not student.grad[0, [1, 3, 6]].any()
    assert teacher.grad is None
    assert token_positions({"input_ids": list(range(7)), "labels": labels[0].tolist()}).tolist() == [0, 2, 4, 5]


def test_teacher_coordinates_preserve_relative_output_loss():
    torch.manual_seed(4)
    r = torch.linalg.qr(torch.randn(32, 32)).Q
    teacher = torch.randn(9, 32)
    student = teacher + .1 * torch.randn_like(teacher)
    torch.testing.assert_close(output_loss(student @ r, teacher @ r), output_loss(student, teacher))
    assert output_loss(teacher @ r, teacher @ r) == 0
    assert output_loss(teacher @ r, teacher) > .1
    assert router_loss(teacher, teacher) == 0


class Moe(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = nn.Linear(8, 4, bias=False)
        self.output = nn.Linear(8, 8, bias=False)

    def forward(self, x):
        return self.output(x) * self.gate(x).softmax(-1)[..., :1]


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = Moe()

    def forward(self, x):
        return x + self.mlp(x)


@pytest.mark.parametrize("scale", [1., .5])
@pytest.mark.parametrize("branches", ["all", "hidden", "auxiliary"])
def test_checkpoint_auxiliary_outputs_and_gradients_are_not_double_counted(scale, branches):
    import copy
    torch.manual_seed(5)
    layer = Layer()
    other = copy.deepcopy(layer)
    x = torch.randn(1, 12, 8).requires_grad_()
    y = x.detach().clone().requires_grad_()
    target = {"positions": torch.tensor([0, 2, 5, 9]), "router": torch.randn(4, 4), "output": torch.randn(4, 8)}
    cfg = recipe(TransformTrainingConfig(), "route")
    def forward(module, value):
        return layer_forward(module, value, {}, target, cfg)
    expected = forward(layer, x)
    actual = checkpoint_outputs(checkpoint(lambda z: forward(other, z), y, use_reentrant=False))
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    for out in (expected, actual):
        loss = out[0].square().mean() if branches != "auxiliary" else 0.
        if branches != "hidden":
            loss = loss + .05 * out[1] + .1 * out[2]
        (scale * loss).backward()
    torch.testing.assert_close(x.grad, y.grad, rtol=0, atol=0)
    for a, b in zip(layer.parameters(), other.parameters()):
        torch.testing.assert_close(a.grad, b.grad, rtol=0, atol=0)
    assert not other.mlp._forward_hooks and not other.mlp.gate._forward_hooks


def test_quality_guards_cannot_trade_heldout_margin_for_nll():
    cfg = replace(TransformTrainingConfig(), quality_guard=True)
    base = {"mean_nll": 2., "block_mean_nll": [2.], "teacher_kl": .1, "teacher_margin": .2}
    good = {**base, "mean_nll": 1.9, "block_mean_nll": [1.9]}
    assert qualifying_validation(base, good, cfg)
    for key in ("teacher_kl", "teacher_margin"):
        assert not qualifying_validation(base, {**good, key: base[key] + .01}, cfg)


def test_heldout_kl_uses_the_same_temperature_across_recipes():
    from types import SimpleNamespace
    from twinquant.training.stages.qat.runner import measure
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.logits = nn.Parameter(torch.randn(1, 7, 19))
        def forward(self, ids, **kwargs):
            return SimpleNamespace(logits=self.logits)
    class Teacher:
        quality_metrics = True
        def __init__(self):
            self.value = torch.randn(1, 7, 19)
        def target(self, block, index, device):
            return self.value.to(device)
    torch.manual_seed(19)
    model, teacher = Model(), Teacher()
    block = {"input_ids": list(range(7)), "labels": list(range(7)), "source": "wikitext"}
    cfg = TransformTrainingConfig(teacher_mode="full", temperature=1.)
    first = measure(model, [block], lambda: False, teacher=teacher, config=cfg)
    second = measure(model, [block], lambda: False, teacher=teacher, config=replace(cfg, temperature=2.))
    assert first["teacher_kl"] == second["teacher_kl"]
    assert first["teacher_kl_temperature"] == second["teacher_kl_temperature"] == 1.


def test_fixed_loss_ablation_changes_only_the_declared_objective():
    base = TransformTrainingConfig(steps=64, accumulation=2, ce_weight=1., kl_weight=.1, temperature=1.)
    a = recipe(base, "margin_t1_nll")
    b = recipe(base, "margin_t1_low_kd_nll")
    c = recipe(base, "kd_t1_nll")
    assert a == replace(recipe(base, "margin_nll"), temperature=1.)
    assert b == replace(a, kl_weight=.1)
    assert c == replace(a, margin_weight=0.)
    assert b == replace(base, margin_weight=.05)
    assert c == replace(base, kl_weight=a.kl_weight)
    assert not any(x.quality_guard or x.router_weight or x.moe_output_weight for x in (a, b, c))


@pytest.mark.parametrize("name", ["baseline", "margin_nll", "margin_t1_nll", "margin_t1_low_kd_nll", "kd_t1_nll"])
def test_train_step_matches_independent_dense_objective_and_gradients(monkeypatch, name):
    from torch.nn import functional as F
    from twinquant.training.stages.qat import runner
    from types import SimpleNamespace

    torch.manual_seed(52)
    model = nn.Module()
    model.logits = nn.Parameter(torch.randn(1, 9, 13))
    model.lm_head = nn.Linear(1, 1)
    teacher = torch.randn_like(model.logits, requires_grad=True)
    labels = torch.tensor([[1, 2, -100, 3, 4, -100, 5, 6, 7]])
    block = {"input_ids": list(range(9)), "labels": labels[0].tolist()}
    cfg = recipe(TransformTrainingConfig(ce_weight=1., kl_weight=.1, temperature=1.,
                 teacher_mode="full", loss_chunk_tokens=3, accumulation=2, regularization=0.), name)
    expected_logits = model.logits.detach().clone().requires_grad_()
    mask = labels[:, 1:] != -100
    t = cfg.temperature
    p = (teacher.detach()[:, :-1] / t).log_softmax(-1)
    q = (expected_logits[:, :-1] / t).log_softmax(-1)
    ce = F.cross_entropy(expected_logits[:, :-1].reshape(-1, 13), labels[:, 1:].reshape(-1))
    kd = (p.exp() * (p - q)).sum(-1)[mask].mean() * t * t
    expected = ce + cfg.kl_weight * kd
    if cfg.margin_weight:
        target, indices = teacher.detach()[:, :-1][mask].topk(8, dim=-1)
        student = expected_logits[:, :-1][mask].gather(-1, indices)
        gaps = F.smooth_l1_loss(student[:, :1] - student[:, 1:], target[:, :1] - target[:, 1:])
        expected = expected + cfg.margin_weight * gaps
    else:
        def forbidden(*args, **kwargs):
            raise AssertionError("Zero-margin recipe evaluated the margin loss")
        monkeypatch.setattr("twinquant.training.moe.quality.margin_loss", forbidden)
    expected_grad = torch.autograd.grad(expected, expected_logits)[0]
    before = model.logits.detach().clone()
    optimizer = torch.optim.SGD([model.logits], lr=.01)
    monkeypatch.setattr(runner, "teacher_target", lambda *args: teacher)
    monkeypatch.setattr(runner, "suffix_logits", lambda *args, **kwargs: model.logits)
    monkeypatch.setattr(runner, "transform_regularizer", lambda *args, **kwargs: model.logits.new_zeros(()))
    def update(*args):
        optimizer.step()
        return {}
    monkeypatch.setattr(runner, "update_transforms", update)
    stats = runner.train_step(model, {"logits": model.logits}, optimizer, [block, block],
                              [None, None], SimpleNamespace(), 0, 1, cfg)
    torch.testing.assert_close(model.logits.grad, expected_grad, rtol=1e-5, atol=1e-7)
    torch.testing.assert_close(model.logits, before - .01 * expected_grad, rtol=1e-6, atol=1e-7)
    assert stats["ce"] == pytest.approx(float(ce.detach()))
    assert stats["teacher_kl"] == pytest.approx(float(kd.detach()))
    assert not model.logits.grad[:, :-1][~mask].any() and not model.logits.grad[:, -1].any()
    assert teacher.grad is None
