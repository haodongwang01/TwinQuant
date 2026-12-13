"""Teacher-fidelity losses, regularizers, and validation selection guards."""

from __future__ import annotations

from dataclasses import replace
import math

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from twinquant.training.modeling.linear import iter_linears
from twinquant.training.stages.qat.config import TransformTrainingConfig


def lowrank_regularizer(model, *, device=None):
    terms = []
    for _, m in iter_linears(model):
        source = getattr(m, "_qat_transform", None)
        if source is None or source.l1_0 is None:
            continue
        if m.L1.requires_grad:
            terms.append(
                (m.L1 - source.l1_0).square().sum() / source.l1_0.square().sum().clamp_min(1e-12)
            )
        if m.L2.requires_grad:
            terms.append(
                (m.L2 - source.l2_0).square().sum() / source.l2_0.square().sum().clamp_min(1e-12)
            )
    device = device or next(model.parameters()).device
    return (
        torch.stack([v.to(device) for v in terms]).mean()
        if terms
        else torch.zeros((), device=device, dtype=torch.float32)
    )


def transform_regularizer(model, *, device=None):
    s_terms, d_terms, seen = [], [], set()
    for _, m in iter_linears(model):
        source = getattr(m, "_qat_transform", None)
        if source is None:
            continue
        if m.R.A.requires_grad:
            s_terms.append(
                (m.R.S() - source.s0).square().sum() / source.s0.square().sum().clamp_min(1e-12)
            )
        owner = m._smooth_ref() if m._smooth_ref else None
        if owner is not None and owner.log_delta.requires_grad and id(owner) not in seen:
            seen.add(id(owner))
            d_terms.append((owner.log_delta - source.log_d0).square().mean())
    device = device or next(model.parameters()).device
    zero = torch.zeros((), device=device, dtype=torch.float32)
    return (torch.stack([v.to(device) for v in s_terms]).mean() if s_terms else zero) + (
        torch.stack([v.to(device) for v in d_terms]).mean() if d_terms else zero
    )


def loss_components(logits, labels, teacher, config):
    """Unweighted CE and T² KL, with checkpointed full-vocabulary chunks."""
    if logits.ndim != 3 or labels.shape != logits.shape[:2]:
        raise ValueError("Logits and labels must have matching batch/sequence dimensions")
    student, target_labels = logits[:, :-1], labels[:, 1:]
    mask = target_labels != -100
    if not bool(mask.any()):
        raise ValueError("Training block has no predicting labels")
    temperature = config.temperature
    if config.teacher_mode == "full":
        if config.kl_weight:
            if not isinstance(teacher, torch.Tensor) or teacher.shape != logits.shape:
                raise ValueError("Full teacher logits must match student logits")
            target = teacher.detach()[:, :-1].reshape(-1, student.shape[-1])
        else:
            target = None
        flat = student.reshape(-1, student.shape[-1])
        labels_flat = target_labels.reshape(-1)

        def chunk(s, y, t):
            s = s.float()
            ce = F.cross_entropy(s, y, reduction="sum")
            kl = s.new_zeros(())
            if t is not None:
                p = F.log_softmax(t.float() / temperature, dim=-1)
                q = F.log_softmax(s / temperature, dim=-1)
                kl = ((p.exp() * (p - q)).sum(-1) * (y != -100)).sum() * temperature**2
            return torch.stack((ce, kl))

        values = []
        for begin in range(0, len(flat), config.loss_chunk_tokens):
            end = begin + config.loss_chunk_tokens
            args = (
                flat[begin:end],
                labels_flat[begin:end],
                target[begin:end] if target is not None else None,
            )
            values.append(
                checkpoint(chunk, *args, use_reentrant=False)
                if torch.is_grad_enabled() and student.requires_grad
                else chunk(*args)
            )
        ce, kl = torch.stack(values).sum(0) / mask.sum()
        return ce, kl
    student = student.float()
    ce = F.cross_entropy(student.reshape(-1, student.shape[-1]), target_labels.reshape(-1))
    if not config.kl_weight:
        return ce, ce.new_zeros(())
    if not isinstance(teacher, dict):
        raise ValueError("Top-k objective requires a teacher probability record")
    target = teacher["logp"].to(student.device).float()
    indices = teacher["indices"].to(student.device)
    if target.shape != indices.shape or target.shape[:-1] != student.shape[:-1]:
        raise ValueError("Teacher record does not match shifted predictions")
    logp = F.log_softmax(student / temperature, dim=-1)
    selected = logp.gather(-1, indices)
    mass = (1 - target.exp().sum(-1)).clamp_min(1e-12)
    other = (1 - selected.exp().sum(-1)).clamp_min(1e-12)
    kl = ((target.exp() * (target - selected)).sum(-1) + mass * (mass.log() - other.log()))[
        mask
    ].mean()
    return ce, kl * temperature**2


def shifted_loss(logits, labels, teacher=None, temperature=2.0, *, config=None):
    config = config or replace(TransformTrainingConfig(), temperature=temperature)
    ce, kl = loss_components(logits, labels, teacher, config)
    return config.ce_weight * ce + config.kl_weight * kl, {
        "ce": float(ce.detach()),
        "teacher_kl": float(kl.detach()),
    }


def gradient_alignment(parameters, ce, kl):
    """Diagnostic coarse gradients; Q is compared in its tangent space."""
    ps = list(parameters.values())
    sparse = any(".mlp.experts." in name for name in parameters)

    def gradients(loss):
        values = torch.autograd.grad(loss, ps, retain_graph=True, allow_unused=sparse)
        result = []
        for name, parameter, gradient in zip(parameters, ps, values):
            if gradient is None:
                if ".mlp.experts." not in name:
                    raise RuntimeError(f"Disconnected diagnostic parameter: {name}")
                # An expert absent from this sample contributes zero to the
                # diagnostic vector. Leave its optimizer gradient untouched.
                gradient = torch.zeros_like(parameter)
            result.append(gradient)
        return result

    gc = gradients(ce)
    gk = (
        gradients(kl)
        if kl.requires_grad
        else [torch.zeros_like(p) for p in ps]
    )
    result = {}
    for kind, suffix in (("q", ".Q"), ("s", ".A"), ("alpha", ".log_alpha"), ("d", ".log_delta")):
        cs, ks = [], []
        for name, p, c, k in zip(parameters, ps, gc, gk):
            if not name.endswith(suffix):
                continue
            if kind == "q":
                c = 0.5 * (p.detach().T @ c - c.T @ p.detach())
                k = 0.5 * (p.detach().T @ k - k.T @ p.detach())
            device = ps[0].device
            cs.append(c.detach().flatten().to(device))
            ks.append(k.detach().flatten().to(device))
        if cs:
            c, k = torch.cat(cs), torch.cat(ks)
            cn, kn = float(c.norm()), float(k.norm())
            result[kind] = {
                "ce_norm": cn,
                "kl_norm": kn,
                "cosine": float((c * k).sum()) / (cn * kn) if cn * kn > 0 else None,
            }
    return result


def teacher_record(logits, topk=64, temperature=2.0):
    predicting = logits[:, :-1].float() / temperature
    top, indices = predicting.topk(min(topk, predicting.shape[-1] - 1), dim=-1)
    return {
        "indices": indices.detach().cpu(),
        "logp": (top - predicting.logsumexp(-1, keepdim=True)).detach().cpu(),
    }


def validation_score(values, config):
    if config.selection_metric == "teacher_kl":
        score = values.get("teacher_kl")
        if score is None or not math.isfinite(score):
            raise ValueError("teacher_kl selection requires finite validation teacher_kl")
        return score
    if config.maximum_longalign_increase is not None:
        return values["domains"]["wikitext"]["mean_nll"]
    return values["mean_nll"]


def qualifying_validation(baseline, candidate, config):
    if len(baseline["block_mean_nll"]) != len(candidate["block_mean_nll"]):
        raise ValueError("Validation block count changed")
    long_ok = (
        config.maximum_longalign_increase is None
        or candidate["domains"]["longalign"]["mean_nll"]
        <= baseline["domains"]["longalign"]["mean_nll"] + config.maximum_longalign_increase
    )
    wiki_ok = (
        config.maximum_wikitext_increase is None
        or candidate["domains"]["wikitext"]["mean_nll"]
        <= baseline["domains"]["wikitext"]["mean_nll"] + config.maximum_wikitext_increase
    )
    if config.selection_metric == "teacher_kl":
        margin_ok = not config.quality_guard or (
            candidate.get("teacher_margin") is not None
            and baseline.get("teacher_margin") is not None
            and math.isfinite(candidate["teacher_margin"])
            and candidate["teacher_margin"] <= baseline["teacher_margin"] + 1e-4
        )
        return (
            margin_ok
            and math.isfinite(candidate["mean_nll"])
            and wiki_ok
            and long_ok
            and validation_score(candidate, config)
            <= validation_score(baseline, config) - config.minimum_kl_gain
            and all(
                math.isfinite(after) and after <= before * (1 + config.maximum_block_regression)
                for before, after in zip(baseline["block_mean_nll"], candidate["block_mean_nll"])
            )
        )
    quality_ok = not config.quality_guard or all(
        candidate.get(key) is not None and baseline.get(key) is not None
        and math.isfinite(candidate[key]) and candidate[key] <= baseline[key] + 1e-8
        for key in ("teacher_kl", "teacher_margin")
    )
    return (
        quality_ok
        and math.isfinite(candidate["mean_nll"])
        and wiki_ok
        and long_ok
        and validation_score(candidate, config)
        <= validation_score(baseline, config) - config.minimum_nll_gain
        and all(
            math.isfinite(after) and after <= before * (1 + config.maximum_block_regression)
            for before, after in zip(baseline["block_mean_nll"], candidate["block_mean_nll"])
        )
    )


