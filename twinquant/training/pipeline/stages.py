"""Top-level stage worker entrypoints: data -> svd -> rotate -> gptq -> train."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import time

import torch

from twinquant.adapters import get_adapter, resolve_adapter
from twinquant.artifacts.io import atomic_json, atomic_save, load
from twinquant.data.recipe import DataRecipe
from twinquant.training.artifacts.prepared import load_prepared, save_prepared
from twinquant.training.artifacts.resume import validate_stage_start
from twinquant.training.modeling import adapt_model, qdq_context, training_cache
from twinquant.training.pipeline.manifest import (
    manifest,
    qat_inputs,
    read,
    selected_blocks,
    source_model,
    validate_source,
    worker_config,
)
from twinquant.training.pipeline.quality_teacher import QualityTeacher
from twinquant.training.stages.data import anchor_index, build_data, prepare_teacher
from twinquant.training.stages.gptq.calibrate import initialize_gptq
from twinquant.training.stages.gptq.rank_training import RankTrainingConfig
from twinquant.training.stages.qat import parallel as qat_parallel
from twinquant.training.stages.qat.checkpoint import tensor_hash
from twinquant.training.stages.qat.config import TransformTrainingConfig
from twinquant.training.stages.qat.evaluation import logit_probe
from twinquant.training.stages.qat.runner import fit_windows, progress
from twinquant.training.stages.qat.transforms import attach_transforms
from twinquant.training.stages.rotation.checkpoint import load_checkpoint, save_checkpoint
from twinquant.training.stages.rotation.distributed import (
    configure_trainables,
    initialize_distributed,
)
from twinquant.training.stages.rotation.runner import RotationRunner, initialize_scales
from twinquant.training.stages.runtime import FullTeacherTargets, prepare_full_teacher
from twinquant.training.stages.telemetry import ExecutionOptions


def stage_data(root, spec, stop):
    validate_stage_start(root, spec, "data")
    config = worker_config(root, spec)
    recipe = DataRecipe(**spec["identity"]["recipe"])
    data = build_data(config, recipe)
    atomic_save(root / "prepared/data.pt", data)
    train, valid, identity = selected_blocks(data, recipe, spec["settings"])
    atomic_json(root / "data/selection.json", identity)
    teacher = (
        get_adapter(spec["settings"]["model_family"]).load_native(config.model_path).to("cuda:0")
    )
    o = config.pipeline_options
    indices = [
        anchor_index(i, recipe)
        for i in range(o.rotation_accumulation * config.options.rotation_steps)
    ]
    prepare_teacher(
        teacher,
        data,
        root / "prepared/teacher",
        torch.device("cuda:0"),
        indices=indices,
        stop_requested=stop,
        temperature=o.rotation_temperature,
        topk=o.rotation_teacher_topk,
        length=o.rotation_length,
    )
    checks = prepare_full_teacher(
        teacher,
        train,
        root / "data/teacher",
        {"source": spec["fingerprint"], "data": identity},
        stop=stop,
    )
    training_cfg = spec["settings"]["training"]
    if training_cfg.get("selection_metric") == "teacher_kl" or training_cfg.get("quality_guard"):
        valid_checks = prepare_full_teacher(
            teacher,
            valid,
            root / "data/teacher_valid",
            {"source": spec["fingerprint"], "data": identity, "split": "validation"},
            stop=stop,
        )
        checks = {"logits_exact": checks["logits_exact"] and valid_checks["logits_exact"]}
    return {
        "teacher_logits_exact": checks["logits_exact"],
        "rotation_blocks": len(set(indices)),
        "train_blocks": len(train),
        "validation_blocks": len(valid),
        "artifacts": ["prepared/data.pt", "data", *(["prepared/teacher"] if indices else [])],
    }


def stage_svd(root, spec, stop):
    validate_stage_start(root, spec, "svd")
    adapter = get_adapter(spec["settings"]["model_family"])
    model = adapter.load_native(spec["paths"]["model"])
    started = time.monotonic()

    def observe(done, total):
        if stop():
            raise InterruptedError("SVD preparation interrupted")
        elapsed = time.monotonic() - started
        progress(
            root,
            "svd",
            completed=done,
            total=total,
            seconds=elapsed,
            estimated_remaining_seconds=elapsed / done * (total - done),
        )

    model = adapt_model(
        model,
        down_bits=8,
        rank=64,
        seed=spec["seed"],
        group_size=spec["identity"].get("group", 32),
        decomposition_device=torch.device("cuda:0"),
        on_layer=observe,
    )
    initialize_scales(model, torch.device("cuda:0"))
    if stop():
        raise InterruptedError("SVD preparation interrupted")
    save_prepared(model, root / "prepared")
    manifest(model, root / "prepared", spec["identity"])
    return {
        "artifacts": [
            "prepared/config.json",
            "prepared/manifest.json",
            "prepared/root.pt",
            *(f"prepared/layer_{i:03d}.pt" for i in range(spec["layout"]["depth"])),
        ]
    }


def stage_rotate(root, spec, stop):
    validate_stage_start(root, spec, "rotate")
    config = worker_config(root, spec)
    latest = root / "latest.json"
    if len(spec["settings"]["gpus"]) == 1 and latest.exists():
        checkpoint = Path(read(latest)["checkpoint"])
        meta = read(checkpoint / "metadata.json")
        if meta.get("stage_name") == "rotate" and meta.get("has_optimizer"):
            config = replace(config, rotation_checkpoint=checkpoint)
    device = initialize_distributed()
    run = RotationRunner(
        config,
        DataRecipe(**spec["identity"]["recipe"]),
        config.pipeline_options.rotation_checkpoint_every,
        device,
        spec["fingerprint"],
    )
    run.rotate(stop_requested=stop)
    return {
        "artifacts": ["checkpoints/rotated"],
        "steps": spec["settings"]["rotation_steps"],
        "training_peak_allocated_bytes": run.state.get("rotation_record", {}).get(
            "training_peak_allocated_bytes", []
        ),
    }


def stage_gptq(root, spec, stop):
    validate_stage_start(root, spec, "gptq")
    model = load_prepared(root / "prepared", 8, group_size=spec["identity"].get("group", 32))
    if spec["settings"].get("execution", {}).get("moe_backend") == "optimized":
        from twinquant.training.moe.backend import install

        install(model, calibration=True)
    configure_trainables(model, "frozen")
    load_checkpoint(root / "checkpoints/rotated", model, fingerprint=spec["fingerprint"])
    data = load(root / "prepared/data.pt")
    settings = spec["settings"]
    local = RankTrainingConfig(**settings["rank_training"])
    recipe = DataRecipe(**spec["identity"]["recipe"])
    blocks = [
        {
            "input_ids": data["splits"].train.blocks[anchor_index(i, recipe)]["input_ids"][
                : settings["calibration_length"]
            ]
        }
        for i in range(local.train_blocks + local.validation_blocks)
    ]
    gptq_extra = settings.get("gptq_enhancements", {})
    report = initialize_gptq(
        model,
        blocks,
        torch.device("cuda:0"),
        effective=True,
        rank_training=local,
        output_refit=True,
        rank_mix=False,
        stop_requested=stop,
        damp=settings["options"]["gptq_damp"],
        block_size=settings["options"]["gptq_block_size"],
        clip_grid=gptq_extra.get("clip_grid", 0),
        pre_gptq_smooth=gptq_extra.get("pre_gptq_smooth", False),
        smooth_alpha=gptq_extra.get("smooth_alpha", 0.5),
        on_layer=lambda done, total, elapsed: progress(
            root,
            "gptq",
            completed=done,
            total=total,
            seconds=elapsed,
            estimated_remaining_seconds=elapsed / done * (total - done),
        ),
    )
    expected_parts = (
        3
        * len(resolve_adapter(model.config).layout(model.config).shapes())
        * spec["layout"]["depth"]
    )
    if len(report["parts"]) != expected_parts:
        raise ValueError("GPTQ did not finish every projection part")
    target = root / "gptq/prepared"
    save_prepared(model, target)
    identity = {
        **spec["identity"],
        "weight_init": "gptq",
        "weight_coordinates": "effective",
        "gptq": {
            "samples": len(blocks),
            "length": settings["calibration_length"],
            "damp": settings["options"]["gptq_damp"],
        },
        "source_fingerprint": spec["fingerprint"],
    }
    meta = manifest(model, target, identity)
    atomic_json(target / "gptq.json", report)
    save_checkpoint(
        root / "gptq/checkpoints/calibrated",
        model,
        [],
        {
            "fingerprint": meta["fingerprint"],
            "trained_layers": [],
            "stage_name": "spread_calibration",
            "weight_coordinates": "effective",
        },
    )
    return {"parts": len(report["parts"]), "artifacts": ["gptq"]}


def stage_train(root, spec, stop):
    validate_stage_start(root, spec, "train")
    qat_parallel.initialize(len(spec["settings"]["gpus"]))
    worker_config(root, spec)
    validate_source(root, spec)
    train, valid, identity = qat_inputs(root, spec)
    print("QAT: loading this run's GPTQ source", flush=True)
    model = source_model(root, spec)
    print("QAT: checking frozen source logits", flush=True)
    with torch.no_grad(), qdq_context(model), training_cache(model, dense=True):
        before = tensor_hash(logit_probe(model, train[0]["input_ids"][:64]))
    training_cfg = spec["settings"]["training"]
    attach_transforms(
        model,
        trainable_scales=training_cfg.get("trainable_scales", False),
        trainable_lowrank=training_cfg.get("trainable_lowrank", False),
    )
    print("QAT: checking zero-step transform parity", flush=True)
    with torch.no_grad(), qdq_context(model), training_cache(model, dense=True):
        if tensor_hash(logit_probe(model, train[0]["input_ids"][:64])) != before:
            raise ValueError("Attaching transforms changed zero-step logits")
    print("QAT: zero-step logits exact; starting window training", flush=True)
    teacher = FullTeacherTargets(root / "data/teacher")
    if "gptq_source" in spec:
        teacher = QualityTeacher(root / "data/teacher", root / "data/quality_teacher")
    elif (root / "data/teacher_valid/manifest.json").exists():
        valid_teacher = FullTeacherTargets(root / "data/teacher_valid")
        valid_teacher.quality_metrics = True
        teacher.validation = valid_teacher
    result = fit_windows(
        model,
        train,
        valid,
        teacher,
        TransformTrainingConfig(**spec["settings"]["training"]),
        root / "qat",
        identity,
        seed=spec["seed"],
        stop=stop,
        execution=ExecutionOptions(
            frozen_gemm=spec["settings"]["training"].get("frozen_gemm", "chunked"),
            moe_backend=spec["settings"].get("execution", {}).get("moe_backend", "reference"),
        ),
    )
    if result["status"] != "complete":
        raise FloatingPointError(result.get("reason", "QAT failed"))
    validate_source(root, spec)
    return {**result, "zero_step_logits_exact": True, "artifacts": ["qat"]}


STAGE_RUNNERS = {
    "data": stage_data,
    "svd": stage_svd,
    "rotate": stage_rotate,
    "gptq": stage_gptq,
    "train": stage_train,
}
