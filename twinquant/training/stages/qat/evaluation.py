"""Validation evaluation, teacher target lookup, and logit probing for QAT."""

from __future__ import annotations

import math

import torch
from torch.nn import functional as F

from twinquant.training.modeling.contexts import qdq_context
import twinquant.training.stages.qat.parallel as qat_parallel
from twinquant.training.stages.qat.objectives import loss_components, teacher_record
from twinquant.training.stages.qat.prefix import suffix_logits


@torch.no_grad()
def teacher_target(teacher, block, index, device, config):
    if not (
        config.kl_weight
        or config.margin_weight
        or config.quality_guard
        or config.selection_metric == "teacher_kl"
    ):
        return None
    if hasattr(teacher, "target"):
        return teacher.target(block, index, device)
    if isinstance(teacher, list):
        return teacher[index]
    if teacher is None:
        raise ValueError("Distillation requires a frozen teacher")
    logits = teacher(torch.tensor([block["input_ids"]], device=device), use_cache=False).logits
    return (
        logits
        if config.teacher_mode == "full"
        else teacher_record(logits, temperature=config.temperature)
    )


def aggregate_nll(nlls, counts):
    total = sum(counts)
    return {"nll": sum(nlls), "tokens": total, "mean_nll": sum(nlls) / total if total else None}


@torch.no_grad()
def measure(model, blocks, stop, *, prefixes=None, start=0, teacher=None, config=None):
    """Disjoint replica samples are merged in the original block order."""
    rows = []
    device = next(model.parameters()).device
    for i, block in enumerate(blocks):
        if not qat_parallel.owns(i):
            continue
        if stop():
            raise InterruptedError("Validation deadline")
        ids = torch.tensor([block["input_ids"]], device=device)
        labels = torch.tensor([block.get("labels", block["input_ids"])], device=device)
        full = (suffix_logits(model, prefixes[i], start) if prefixes is not None
                else model(ids, use_cache=False).logits)
        logits, targets = full[:, :-1].float(), labels[:, 1:].to(full.device)
        labels = labels.to(full.device)
        count = int((targets != -100).sum())
        if not count:
            raise ValueError("Validation block has no labels")
        token_nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                                    targets.reshape(-1), reduction="none").reshape_as(targets)
        # Keep the original reduced CE arithmetic in the configuration-free path.
        nll = (F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="sum")
               if config is None else token_nll.sum())
        row = {"index": i, "nll": float(nll), "count": count, "positions": {}}
        if config is not None:
            for key, part in (("prefix_1024", slice(None, 1023)), ("after_1024", slice(1023, None))):
                row["positions"][key] = (float(token_nll[:, part].sum()), int((targets[:, part] != -100).sum()))
            if teacher is not None:
                target = teacher_target(teacher, block, i, full.device, config)
                # Compare candidates at T=1 even when their training KD uses T=2.
                from dataclasses import replace
                quality_metrics = (
                    config.quality_guard
                    or config.selection_metric == "teacher_kl"
                    or getattr(teacher, "quality_metrics", False)
                )
                metric_config = replace(config, temperature=1.0) if quality_metrics else config
                _, kl = loss_components(full, labels, target, metric_config)
                row["kl"] = float(kl) * count
                if quality_metrics:
                    from twinquant.training.moe.quality import margin_loss
                    row["margin"] = float(margin_loss(full, labels, target)) * count
                del target, kl
        rows.append(row)
        del full, logits, token_nll, nll
    rows = sorted(qat_parallel.gather(rows), key=lambda row: row["index"])
    if [row["index"] for row in rows] != list(range(len(blocks))):
        raise ValueError("Distributed validation must cover every block exactly once")
    nlls, counts = [r["nll"] for r in rows], [r["count"] for r in rows]
    mean = sum(nlls) / sum(counts)
    result = {"mean_nll": mean, "selection_ppl": math.exp(mean), "selection_nll": sum(nlls),
              "prediction_tokens": sum(counts), "validation_blocks": len(blocks),
              "block_nll": nlls, "block_tokens": counts,
              "block_mean_nll": [a / b for a, b in zip(nlls, counts)]}
    if config is not None:
        domains = sorted({b.get("source", "unknown") for b in blocks})
        result["domains"] = {
            source: aggregate_nll([nlls[i] for i, b in enumerate(blocks) if b.get("source", "unknown") == source],
                                  [counts[i] for i, b in enumerate(blocks) if b.get("source", "unknown") == source])
            for source in domains}
        result["positions"] = {key: aggregate_nll([r["positions"][key][0] for r in rows],
                                                   [r["positions"][key][1] for r in rows])
                               for key in ("prefix_1024", "after_1024")}
        result["ce"] = mean
        result["teacher_kl"] = sum(r["kl"] for r in rows) / sum(counts) if "kl" in rows[0] else None
        if "margin" in rows[0]:
            result["teacher_kl_temperature"] = 1.0
            result["teacher_margin"] = sum(r["margin"] for r in rows) / sum(counts)
    return result


def logit_probe(model, ids):
    with torch.no_grad():
        return model(
            torch.tensor([ids], device=next(model.parameters()).device), use_cache=False
        ).logits

