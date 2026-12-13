"""Windowed QAT training loop."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import time

import torch
from torch.nn import functional as F

from twinquant.artifacts.io import atomic_json
from twinquant.training.modeling.cache import (
    configure_training_gemm,
    frozen_training_cache,
    training_cache_stats,
)
from twinquant.training.modeling.contexts import qdq_context
from twinquant.training.modeling.linear import iter_linears
import twinquant.training.stages.qat.parallel as qat_parallel
from twinquant.training.stages.qat.checkpoint import (
    SNAPSHOT_FORMAT,
    frozen_tensor_hashes,
    load_training,
    restore_rng,
    rng_state,
    save_training,
    tensor_hash,
    transform_movement,
)
from twinquant.training.stages.qat.evaluation import (
    aggregate_nll,
    logit_probe,
    measure,
    teacher_target,
)
from twinquant.training.stages.qat.objectives import (
    gradient_alignment,
    loss_components,
    lowrank_regularizer,
    qualifying_validation,
    teacher_record,
    transform_regularizer,
    validation_score,
)
from twinquant.training.stages.qat.prefix import (
    advance_prefix,
    capture_prefix,
    suffix_logits,
)
from twinquant.training.stages.qat.transforms import (
    build_optimizer,
    configure_window,
    restore_transforms,
    transform_parameters,
    transform_state,
    update_transforms,
    validate_transforms,
)
from twinquant.training.stages.telemetry import ExecutionOptions, TrainingTimer


def now():
    return datetime.now(timezone.utc).isoformat()


def sample_order(blocks, seed):
    """A local RNG preserves the same balanced schedule across arms and resumes."""
    wiki = [i for i, b in enumerate(blocks) if b["source"] == "wikitext"]
    long = [i for i, b in enumerate(blocks) if b["source"] == "longalign"]
    if not long or not wiki or len(wiki) % len(long) != 0:
        raise ValueError("Objective training requires an integer WikiText:LongAlign mixture")
    ratio = len(wiki) // len(long)
    rng = random.Random(seed)
    rng.shuffle(wiki)
    rng.shuffle(long)
    return [i for j in range(len(long)) for i in (*wiki[ratio * j : ratio * (j + 1)], long[j])]


def progress(path, stage, **values):
    if not qat_parallel.writer():
        return
    atomic_json(path / "progress.json", {"stage": stage, "updated_at": now(), **values})
    print(json.dumps({"stage": stage, **values}, ensure_ascii=False), flush=True)


def train_step(
    model,
    params,
    optimizer,
    train,
    prefixes,
    teacher,
    start,
    step,
    config,
    *,
    order=None,
    diagnostics=False,
    moe_backend="reference",
    trace=None,
    total_steps=None,
    lr_scale=1.0,
):
    from twinquant.training.stages.telemetry import phase

    check_preparation = None
    if getattr(model, "_moe_effective_preparation", False):
        from twinquant.training.kernels.effective_preparation_graph import check_errors

        check_preparation = check_errors
    model.zero_grad(set_to_none=True)
    values, alignment = [], None
    for micro in qat_parallel.microbatches(config.accumulation):
        index = ((step - 1) * config.accumulation + micro) % len(train)
        if order is not None:
            index = order[index]
        with phase(trace, "teacher"):
            target = teacher_target(teacher, train[index], index, model.lm_head.weight.device, config)
        with phase(trace, "student_forward"):
            auxiliary = bool(config.router_weight or config.moe_output_weight)
            if auxiliary:
                if not hasattr(teacher, "auxiliary"):
                    raise ValueError("MoE auxiliary objectives require sampled teacher targets")
                logits, router, reconstruction = suffix_logits(
                    model, prefixes[index], start, quality_targets=teacher.auxiliary(train[index], index),
                    quality_config=config)
            else:
                logits = suffix_logits(model, prefixes[index], start)
                router = reconstruction = logits.new_zeros((), dtype=torch.float32)
            if check_preparation is not None:
                check_preparation()
        with phase(trace, "objective"):
            labels = torch.tensor([train[index]["labels"]], device=logits.device)
            ce, kl = loss_components(logits, labels, target, config)
            from twinquant.training.moe.quality import margin_loss
            margin = margin_loss(logits, labels, target) if config.margin_weight else ce.new_zeros(())
            loss = (
                config.ce_weight * ce
                + config.kl_weight * kl
                + config.regularization * transform_regularizer(model, device=logits.device)
            )
            # Do not add even a zero-valued auxiliary op to the baseline graph.
            if auxiliary:
                loss = loss + config.router_weight * router + config.moe_output_weight * reconstruction
            if config.margin_weight:
                loss = loss + config.margin_weight * margin
            if config.trainable_lowrank and config.lowrank_regularization:
                loss = loss + config.lowrank_regularization * lowrank_regularizer(
                    model, device=logits.device
                )
        if not qat_parallel.all_finite(loss):
            raise FloatingPointError("Nonfinite end-to-end loss")
        if diagnostics and micro == 0:
            with phase(trace, "gradient_diagnostics"):
                alignment = gradient_alignment(params, ce, kl)
        with phase(trace, "backward"):
            (loss / config.accumulation).backward()
            if check_preparation is not None:
                check_preparation()
        values.append({"ce": float(ce.detach()), "teacher_kl": float(kl.detach()),
                       "router_kl": float(router.detach()), "moe_output_nmse": float(reconstruction.detach()),
                       "teacher_margin": float(margin.detach())})
        del logits, loss, ce, kl, target, router, reconstruction, margin
    with phase(trace, "gradient_sync"):
        qat_parallel.synchronize_gradients(params)
        values = qat_parallel.gather(values)
    with phase(trace, "gradient_statistics"):
        if moe_backend == "optimized":
            from twinquant.training.stages.qat.moe_updates import gradient_norms

            gradients = gradient_norms(params)
        else:
            gradients = {
                kind: max(
                    (
                        float(p.grad.norm())
                        for n, p in params.items()
                        if n.endswith(suffix) and p.grad is not None
                    ),
                    default=0.0,
                )
                for kind, suffix in (
                    ("q", ".Q"),
                    ("s", ".A"),
                    ("alpha", ".log_alpha"),
                    ("d", ".log_delta"),
                    ("scale", ".log_scale"),
                    ("l1", ".L1"),
                    ("l2", ".L2"),
                )
            }
    with phase(trace, "optimizer"):
        if moe_backend == "optimized":
            from twinquant.training.stages.qat.moe_updates import update

            movement = update(model, params, optimizer, step, config)
        else:
            if total_steps is None and lr_scale == 1.0:
                movement = update_transforms(model, params, optimizer, step, config)
            else:
                movement = update_transforms(
                    model,
                    params,
                    optimizer,
                    step,
                    config,
                    total_steps=total_steps,
                    lr_scale=lr_scale,
                )
    result = {
        "step": step,
        **{k: sum(v[k] for v in values) / len(values) for k in values[0]},
        "gradient_norms": gradients,
        **movement,
    }
    if diagnostics:
        result["gradient_alignment"] = alignment
    return result


def fit_windows(
    model,
    train,
    valid,
    teacher,
    config,
    folder,
    identity,
    *,
    seed=0,
    stop=lambda: False,
    execution=None,
):
    """Train existing transforms; caller owns source loading and final export."""
    folder = Path(folder)
    checkpoint = folder / "training.pt"
    if checkpoint.exists():
        from twinquant.training.artifacts.resume import model_device_count, require_single_device, run_device_count

        require_single_device(model_device_count(model), run_device_count(folder.parent))
    from twinquant.training.modeling.integer import configure_arithmetic

    expected_arithmetic = identity.get("config", {}).get("arithmetic", "qdq")
    if expected_arithmetic != config.arithmetic:
        raise ValueError("Training identity disagrees with QAT arithmetic")
    configure_arithmetic(model, config.arithmetic)
    execution = execution or ExecutionOptions(frozen_gemm=config.frozen_gemm)
    if execution.moe_backend == "optimized":
        from twinquant.training.moe.backend import install

        install(model)
    if execution.incremental_prefix and getattr(model.config, "attention_dropout", 0):
        raise ValueError("Incremental frozen prefixes require zero attention dropout")
    timer = TrainingTimer(folder.parent / "performance" / (folder.name + ".json"))
    if execution.moe_backend == "optimized":
        from twinquant.training.moe.backend import VERSION

        timer.extra["execution"] = {"moe_backend": "optimized", "version": VERSION}
    checkpoint = folder / "training.pt"
    print("QAT: hashing immutable source tensors", flush=True)
    frozen_hashes = frozen_tensor_hashes(model)
    payload = load_training(checkpoint, model, identity, resume=True) if checkpoint.exists() else None
    state = (
        payload["progress"]
        if payload
        else {"window": 0, "step": 0, "completed": [], "current": None}
    )
    if state.get("failure"):
        raise ValueError(
            "A numerical-failure snapshot cannot resume; use a new run after fixing the cause"
        )
    model.train()
    optimizer = None
    prefixes = validation_prefixes = None
    prefix_start = None
    outcome = "failed"
    try:
        with qdq_context(model), frozen_training_cache(
            model, validation_cache=execution.validation_cache
        ):
            base_windows = math.ceil(len(model.model.layers) / config.window_size)
            windows = base_windows * (2 if config.second_pass_steps > 0 else 1)
            for window in range(state["window"], windows):
                if stop():
                    raise InterruptedError("Training reserve reached")
                second_pass = window >= base_windows
                window_index = window - base_windows if second_pass else window
                start = window_index * config.window_size
                window_steps = config.second_pass_steps if second_pass else config.steps
                window_lr_scale = config.second_pass_lr_scale if second_pass else 1.0
                if second_pass and window == base_windows:
                    prefix_start = None
                print(
                    f"QAT: preparing window {window + 1}/{windows} at layer {start}"
                    + (" (pass 2)" if second_pass else ""),
                    flush=True,
                )
                timer.window = window
                params = configure_window(model, "qsd", start, config)
                configure_training_gemm(model, start + config.window_size, execution.frozen_gemm)
                optimizer = build_optimizer(params, config, lr_scale=window_lr_scale)
                resumed = (
                    payload is not None
                    and payload["progress"]["window"] == window
                    and state["current"] is not None
                )
                if resumed:
                    optimizer.load_state_dict(payload["optimizer"])
                with timer.measure("prefix"):
                    if execution.incremental_prefix and prefix_start is not None:
                        for values in (prefixes, validation_prefixes):
                            for i, prefix in enumerate(values):
                                values[i] = advance_prefix(model, prefix, prefix_start, start)
                        layers = start - prefix_start
                    else:
                        prefixes = [capture_prefix(model, block, start) for block in train]
                        validation_prefixes = [capture_prefix(model, block, start) for block in valid]
                        layers = start
                    timer.counts["prefix_sample_layers"] = timer.counts.get(
                        "prefix_sample_layers", 0
                    ) + layers * (len(train) + len(valid))
                    prefix_start = start
                order = sample_order(train, seed + window)

                def validation():
                    with timer.measure("validation"):
                        value = measure(
                            model, valid, stop, prefixes=validation_prefixes,
                            start=start, config=config, teacher=getattr(teacher, "validation", None),
                        )
                        timer.counts["validation_blocks"] = timer.counts.get("validation_blocks", 0) + len(valid)
                    with timer.measure("training_probe"):
                        value["training_probe"] = measure(
                            model, train[:16], stop, prefixes=prefixes[:16],
                            start=start, teacher=teacher, config=config,
                        )
                        timer.counts["training_probe_blocks"] = timer.counts.get("training_probe_blocks", 0) + min(16, len(train))
                    return value

                def save():
                    with timer.measure("checkpoint"):
                        save_training(checkpoint, model, optimizer, identity, state)
                    timer.write("running", **training_cache_stats(model))

                def qualifies(values):
                    return qualifying_validation(current["baseline"], values, config)

                def score(values):
                    return validation_score(values, config)

                if resumed:
                    restore_rng(payload["rng"])
                else:
                    if (
                        model.config.model_type == "qwen3_moe"
                        and execution.incremental_prefix
                        and state["completed"]
                    ):
                        # The previous window restores exactly this best state.
                        # Advancing its frozen prefix changes no model outputs;
                        # retain the already measured full validation/probe.
                        baseline = state["completed"][-1]["best"]
                        timer.counts["reused_baselines"] = timer.counts.get("reused_baselines", 0) + 1
                    else:
                        baseline = validation()
                    state.update(
                        window=window,
                        step=0,
                        current={
                            "start_state": transform_state(model),
                            "best_state": transform_state(model),
                            "baseline": baseline,
                            "best": baseline,
                            "best_step": 0,
                            "validation": [{"step": 0, **baseline}],
                            "training": [],
                        },
                    )
                    save()
                current = state["current"]
                if state["step"] > current["validation"][-1]["step"] and (
                    state["step"] % config.interval == 0 or state["step"] == window_steps
                ):
                    values = validation()
                    current["validation"].append({"step": state["step"], **values})
                    if qualifies(values) and score(values) < score(current["best"]):
                        current.update(
                            best=values, best_step=state["step"], best_state=transform_state(model)
                        )
                    save()
                for step in range(state["step"] + 1, window_steps + 1):
                    if stop():
                        raise InterruptedError("Training reserve reached")
                    t = time.perf_counter()
                    stats = train_step(
                        model,
                        params,
                        optimizer,
                        train,
                        prefixes,
                        teacher,
                        start,
                        step,
                        config,
                        order=order,
                        diagnostics=step in (1, window_steps),
                        moe_backend=execution.moe_backend,
                        total_steps=window_steps,
                        lr_scale=window_lr_scale,
                    )
                    current["training"].append({**stats, "seconds": time.perf_counter() - t})
                    timer.counts["optimizer_updates"] = timer.counts.get("optimizer_updates", 0) + 1
                    timer.counts["micro_batches"] = timer.counts.get("micro_batches", 0) + config.accumulation
                    tokens = sum(len(train[order[((step - 1) * config.accumulation + micro) % len(train)]]["input_ids"])
                                 for micro in range(config.accumulation))
                    timer.counts["update_tokens"] = timer.counts.get("update_tokens", 0) + tokens
                    values = timer.windows.setdefault(str(window), {})
                    values["update"] = values.get("update", 0.0) + current["training"][-1]["seconds"]
                    state["step"] = step
                    progress(folder, "training", window=window + 1, windows=windows,
                             step=step, steps=window_steps, step_seconds=current["training"][-1]["seconds"])
                    if step % config.interval == 0 or step == window_steps:
                        values = validation()
                        current["validation"].append({"step": step, **values})
                        if qualifies(values) and score(values) < score(current["best"]):
                            current.update(
                                best=values, best_step=step, best_state=transform_state(model)
                            )
                        save()
                        progress(
                            folder,
                            "training",
                            arm="qsd",
                            window=window + 1,
                            windows=windows,
                            step=step,
                            steps=window_steps,
                            validation_nll=values["mean_nll"],
                            validation_kl=values.get("teacher_kl"),
                            best_step=current["best_step"],
                        )
                restore_transforms(model, current["best_state"])
                summary = {
                    k: v for k, v in current.items() if k not in ("start_state", "best_state")
                }
                summary.update(
                    window=window,
                    start=start,
                    accepted=current["best_step"] > 0,
                    transform=validate_transforms(model),
                    movement=transform_movement(model, current["start_state"]),
                )
                state["completed"].append(summary)
                if qat_parallel.writer():
                    atomic_json(folder / "windows" / f"{window:02d}.json", summary)
                state.update(window=window + 1, step=0, current=None)
                with timer.measure("checkpoint"):
                    save_training(checkpoint, model, None, identity, state)
                timer.write("running", **training_cache_stats(model))
                optimizer = payload = None
                if not execution.incremental_prefix:
                    prefixes = validation_prefixes = None
            model.requires_grad_(False)
            outcome = "updates_complete"
    except FloatingPointError as error:
        outcome = "numerical_failure"
        if state["current"] is not None:
            restore_transforms(model, state["current"]["start_state"])
        state["failure"] = str(error)
        save_training(checkpoint, model, None, identity, state)
        return {
            "status": "numerical_failure",
            "arm": "qsd",
            "reason": str(error),
            "windows": state["completed"],
        }
    except InterruptedError:
        outcome = "interrupted"
        save_training(checkpoint, model, optimizer, identity, state)
        raise
    finally:
        timer.write(outcome)
    print("QAT: verifying immutable source tensors after training", flush=True)
    after = frozen_tensor_hashes(model)
    if after != frozen_hashes:
        timer.write("failed", error="Frozen GPTQ/base tensors changed")
        raise ValueError("Frozen GPTQ/base tensors changed during transform training")
    if qat_parallel.writer():
        atomic_json(
            folder / "frozen_tensor_audit.json",
            {"passed": True, "tensor_count": len(after), "sha256": after},
        )
    timer.write("complete")
    return {
        "status": "complete",
        "windows": state["completed"],
        "accepted_windows": sum(w["accepted"] for w in state["completed"]),
    }
