"""Run manifests, recipe resolution, source-QAT validation, and artifact inventories."""

from __future__ import annotations

from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

from twinquant.adapters import ModelLayout, resolve_adapter
from twinquant.adapters.config import model_config
from twinquant.artifacts.io import atomic_json, load, read_json
from twinquant.data.recipe import DataRecipe
from twinquant.paths import PROJECT_ROOT
from twinquant.training.artifacts.prepared import load_prepared
from twinquant.training.artifacts.resume import validate_run_resume
from twinquant.training.modeling.integer import configure_arithmetic
from twinquant.training.pipeline.config import DEFAULT_TRAIN_OUTPUT, TrainConfig, training_summary
from twinquant.training.pipeline.options import PipelineOptions, resolve_options
from twinquant.training.pipeline.recipes import (
    DENSE_TRAINING_DEFAULTS,
    QUALITY_DEFAULTS,
    dense_quality_settings,
    recipe as apply_moe_recipe,
)
from twinquant.training.stages.data import anchor_index, fingerprint
from twinquant.training.stages.gptq.rank_training import RankTrainingConfig
from twinquant.training.stages.qat.config import TransformTrainingConfig
from twinquant.training.stages.qat.parallel import devices as qat_devices
from twinquant.training.stages.qat.transforms import attach_transforms
from twinquant.training.stages.rotation.distributed import configure_trainables
from twinquant.training.stages.runtime import place_model

STAGES = ("data", "svd", "rotate", "gptq", "train")
PROTOCOL = "twinquant_fresh_ce_kd_v2"


def read(path):
    return read_json(path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def recipe_settings(config):
    o = resolve_options(config)
    recipe = DataRecipe(
        block_size=o.block_length,
        wiki_validation_block_size=min(3840, o.block_length),
        wiki_train_blocks=o.wiki_train_blocks,
        longalign_train_blocks=o.longalign_train_blocks,
        wiki_per_long=o.wiki_per_long,
        max_grad_norm=o.rotation_max_grad_norm,
    )
    qat = TransformTrainingConfig(
        frozen_gemm=config.qat_frozen_gemm,
        arithmetic=config.qat_arithmetic,
        window_size=o.qat_window_size,
        steps=o.qat_steps,
        interval=o.qat_interval,
        accumulation=o.qat_accumulation,
        q_start=o.qat_q_start,
        q_end=o.qat_q_end,
        s_lr=o.qat_s_lr,
        alpha_lr=o.qat_alpha_lr,
        d_lr=o.qat_d_lr,
        regularization=o.qat_regularization,
        ce_weight=o.qat_ce_weight,
        kl_weight=o.qat_kd_weight,
        temperature=o.qat_temperature,
        teacher_mode="full",
        loss_chunk_tokens=o.qat_loss_chunk_tokens,
        minimum_nll_gain=o.qat_minimum_nll_gain,
        maximum_block_regression=o.qat_maximum_block_regression,
        maximum_longalign_increase=o.qat_maximum_longalign_increase,
    )
    local = RankTrainingConfig(
        steps=o.rank_steps,
        q_only_steps=o.rank_q_only_steps,
        train_blocks=o.gptq_samples - o.gptq_validation_blocks,
        validation_blocks=o.gptq_validation_blocks,
        batch_tokens=o.rank_batch_tokens,
        validation_tokens=o.rank_validation_tokens,
        interval=o.rank_interval,
        step_start=o.rank_q_start,
        step_end=o.rank_q_end,
        a_lr=o.rank_s_lr,
        alpha_lr=o.rank_alpha_lr,
        spread_weight=o.rank_spread_weight,
        s_regularization=o.rank_regularization,
        seed=config.seed,
    )
    qat = apply_moe_recipe(qat, config.moe_quality)
    dense_preset = dense_quality_settings(config.dense_quality, phase=config.phase)
    if dense_preset["training"]:
        qat = replace(qat, **dense_preset["training"])
    training = asdict(qat)
    for key, default in {**QUALITY_DEFAULTS, **DENSE_TRAINING_DEFAULTS}.items():
        if training[key] == default:
            training.pop(key)
    # Preserve the existing default recipe fingerprint and snapshot identity.
    if training["frozen_gemm"] == "chunked":
        training.pop("frozen_gemm")
    if training["arithmetic"] == "qdq":
        training.pop("arithmetic")
    settings = {
        "protocol": PROTOCOL,
        "smoke": config.phase == "smoke",
        "rotation_steps": o.rotation_steps,
        "rotation_scale_mode": "preserve",
        "train_blocks": o.qat_train_blocks,
        "validation_blocks": o.qat_validation_blocks,
        "block_length": o.qat_length,
        "calibration_length": o.gptq_length,
        "rank_training": asdict(local),
        "training": training,
        "options": asdict(o),
        "post_training_gptq": False,
        "new_hadamard": False,
        "output_refit": True,
    }
    if config.dense_quality != "baseline":
        settings["dense_quality"] = config.dense_quality
    if dense_preset["gptq"]:
        settings["gptq_enhancements"] = dense_preset["gptq"]
    if config.moe_backend == "optimized":
        from twinquant.training.moe.backend import VERSION

        settings["execution"] = {"moe_backend": "optimized", "version": VERSION}
    return recipe, settings


def artifact_inventory(root, paths):
    result = {}
    for name in paths:
        path = root / name
        entries = sorted((p for p in path.rglob("*") if p.is_file())) if path.is_dir() else [path]
        if not entries:
            raise ValueError(f"Empty stage artifact: {path}")
        for entry in entries:
            stat = entry.stat()
            result[str(entry.relative_to(root))] = {
                "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
                **(
                    {"sha256": hashlib.sha256(entry.read_bytes()).hexdigest()}
                    if entry.suffix == ".json"
                    else {}
                ),
            }
    return result


def selected_blocks(data, recipe, settings):
    count = settings["train_blocks"] + settings["validation_blocks"]
    length = settings["block_length"]
    rows, ids = ([], [])
    for index in (anchor_index(i, recipe) for i in range(count)):
        block = data["splits"].train.blocks[index]
        key = data["splits"].train.block_ids[index]
        rows.append(
            {
                name: list(block.get(name, block["input_ids"])[:length])
                for name in ("input_ids", "labels")
            }
        )
        rows[-1]["source"] = key.split(":")[0]
        ids.append(key)
    if len(set(ids)) != count or len({digest(b["input_ids"]) for b in rows}) != count:
        raise ValueError("QAT train/validation blocks overlap")
    if any((len(b["input_ids"]) != length or len(b["labels"]) != length for b in rows)):
        raise ValueError("QAT block is shorter than the requested length")
    n = settings["train_blocks"]
    return (
        rows[:n],
        rows[n:],
        {
            "ids": ids,
            "tokens": [digest(b) for b in rows],
            "train_count": n,
            "validation_count": count - n,
            "length": length,
            "validation_exposure": "Held out from final QAT updates; may be used in rotation warmup",
        },
    )


def initialize_source(config):
    """Validate and reference an immutable completed GPTQ source for fresh QAT."""
    source = Path(config.gptq_source_run).resolve()
    old = read(source / "pipeline.json")
    gptq = read(source / "gptq/prepared/manifest.json")
    if gptq["identity"].get("source_fingerprint") != old["fingerprint"]:
        raise ValueError("GPTQ source fingerprint does not match its run")
    if gptq["identity"].get("weight_coordinates") != "effective":
        raise ValueError("Source-QAT requires completed effective GPTQ weights")
    if Path(old["paths"]["model"]).resolve() != config.model_path.resolve():
        raise ValueError("Requested original model differs from the GPTQ source")
    if not (source / "stages/gptq.json").is_file():
        raise ValueError("Source GPTQ stage is not committed")
    hf = model_config(config.model_path)
    adapter = resolve_adapter(hf, config.model_family)
    if adapter.family != "qwen3_moe":
        raise ValueError("Source-QAT quality studies currently require Qwen3 MoE")
    layout = adapter.layout(hf)
    if asdict(layout) != old["layout"]:
        raise ValueError("Source model layout changed")
    ids = (config.gpus or "0,1,2,3").split(",")
    if len(ids) not in (2, 4) or len(set(ids)) != len(ids) or any(not x.isdecimal() for x in ids):
        raise ValueError("MoE source-QAT requires two or four distinct GPU IDs")
    options = config.options.validate(2)
    if options.qat_accumulation % (len(ids) // 2):
        raise ValueError("QAT accumulation must be divisible by the replica count")
    root = config.output_root
    if root == DEFAULT_TRAIN_OUTPUT:
        root = root / ("moe-quality-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ"))
    root = root.resolve()
    for protected in (
        source,
        config.model_path.resolve(),
        Path(old["paths"]["wiki"]),
        Path(old["paths"]["longalign"]),
    ):
        if root == protected or root in protected.parents or protected in root.parents:
            raise ValueError("New QAT output must be separate from source, model and data")
    if root.exists() and any(root.iterdir()):
        raise ValueError("Source-QAT requires a new output directory and a fresh optimizer")
    config = replace(
        config,
        output_root=root,
        model_family=adapter.family,
        gpus=",".join(ids),
        smooth_dataset=Path(old["paths"]["wiki"]),
        longalign_path=Path(old["paths"]["longalign"]),
        pipeline_options=options,
    )
    _, settings = recipe_settings(config)
    settings.update(
        gpus=ids,
        model_family=adapter.family,
        moe_quality=config.moe_quality,
        smoke=old["settings"]["smoke"],
    )
    if len(ids) == 4:
        settings["qat_topology"] = {"replicas": 2, "devices_per_replica": 2, "physical_devices": 4}
    data = load(source / "prepared/data.pt")
    _, _, selection = selected_blocks(data, DataRecipe(**old["identity"]["recipe"]), settings)
    saved_selection = read(source / "data/selection.json")
    if selection != saved_selection:
        raise ValueError("QAT source data selection changed; use the original full recipe")
    teacher = read(source / "data/teacher/manifest.json")
    if teacher["identity"]["identity"] != {"source": old["fingerprint"], "data": selection}:
        raise ValueError("Source teacher identity mismatch")
    identity = {**old["identity"], "training_protocol": settings, "seed": config.seed}
    inventory = artifact_inventory(source, ["gptq/prepared", "prepared/data.pt", "data/teacher"])
    expected_layers = [f"gptq/prepared/layer_{i:03d}.pt" for i in range(layout.depth)]
    if any(name not in inventory for name in (*expected_layers, "gptq/prepared/root.pt")):
        raise ValueError("Source GPTQ layer artifacts are incomplete")
    spec = {
        "fingerprint": digest(identity),
        "identity": identity,
        "settings": settings,
        "layout": asdict(layout),
        "paths": old["paths"],
        "seed": config.seed,
        "gptq_source": {"root": str(source), "fingerprint": gptq["fingerprint"], "inventory": inventory},
    }
    root.mkdir(parents=True, exist_ok=True)
    for name in ("gptq/prepared", "prepared/data.pt", "data/teacher"):
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.symlink_to(source / name, target_is_directory=(source / name).is_dir())
    atomic_json(root / "data/selection.json", selection)
    atomic_json(root / "pipeline.json", spec)
    atomic_json(
        root / "resolved_config.json",
        json.loads(json.dumps(training_summary(config, layout), default=str)),
    )
    return root, spec


def validate_source(root, spec):
    """Source references must remain unchanged throughout a quality candidate."""
    if "gptq_source" not in spec:
        return
    source = Path(spec["gptq_source"]["root"])
    for name in ("gptq/prepared", "prepared/data.pt", "data/teacher"):
        if (root / name).resolve() != (source / name).resolve():
            raise ValueError("Source-QAT artifact reference was redirected")
    actual = artifact_inventory(source, ["gptq/prepared", "prepared/data.pt", "data/teacher"])
    if actual != spec["gptq_source"]["inventory"]:
        raise ValueError("Immutable GPTQ source artifacts changed")


def initialize(config):
    if config.phase == "qat":
        return initialize_source(config)
    if config.resume_run or config.rotation_checkpoint:
        validate_run_resume(config.output_root, config.gpus)
    from transformers import AutoConfig

    if int(os.environ.get("WORLD_SIZE", 1)) != 1:
        raise ValueError(
            "Launch ce_kd with python or the shell script; it starts distributed rotation internally"
        )
    if config.phase not in ("all", "smoke"):
        raise ValueError(
            "ce_kd accepts --phase all/smoke and --resume-run, without legacy stage/checkpoint arguments"
        )
    model_path = config.model_path.resolve()
    if (model_path / "twinquant.json").exists():
        raise ValueError("Training starts from original HF weights; deployments cannot resume training")
    hf_config = AutoConfig.from_pretrained(model_path, local_files_only=True)
    adapter = resolve_adapter(hf_config, config.model_family)
    if config.moe_backend == "optimized" and adapter.family != "qwen3_moe":
        raise ValueError("The optimized MoE backend requires qwen3_moe")
    layout = adapter.layout(hf_config)
    if not any(model_path.glob("*.safetensors")) and (
        not any(model_path.glob("pytorch_model*.bin"))
    ):
        raise ValueError("ce_kd requires original Hugging Face model weights")
    for path in (config.smooth_dataset, config.longalign_path):
        if not path.exists():
            raise FileNotFoundError(path)
    gpu_ids = (
        config.gpus
        or os.environ.get("CUDA_VISIBLE_DEVICES")
        or ("0,1" if layout.depth >= 64 or adapter.family == "qwen3_moe" else "0")
    )
    ids = gpu_ids.split(",")
    if len(ids) not in (1, 2) or len(set(ids)) != len(ids) or any((not x.isdecimal() for x in ids)):
        raise ValueError("--gpus must contain one or two distinct integer GPU IDs")
    if layout.depth >= 64 and len(ids) != 2:
        raise ValueError("The 32B profile requires two GPUs, for example --gpus 0,1")
    if adapter.family == "qwen3_moe" and layout.experts >= 128 and len(ids) != 2:
        raise ValueError("Qwen3-30B-A3B training requires two GPUs, for example --gpus 0,1")
    if config.resume_run or config.rotation_checkpoint:
        validate_run_resume(config.output_root, gpu_ids)
    root = config.output_root
    if root == DEFAULT_TRAIN_OUTPUT:
        if config.resume_run:
            raise ValueError("--resume-run requires an explicit --output-root")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        root = PROJECT_ROOT / "runs" / f"{model_path.name.lower()}-ce-kd-{stamp}"
    root = root.resolve()
    for path in (model_path, config.smooth_dataset.resolve(), config.longalign_path.resolve()):
        if root == path or root in path.parents or path in root.parents:
            raise ValueError("Output must be separate from original models and datasets")
    config = replace(
        config, model_path=model_path, model_family=adapter.family, output_root=root, gpus=gpu_ids
    )
    recipe, settings = recipe_settings(config)
    options = resolve_options(config).validate(len(ids))
    if options.block_length > hf_config.max_position_embeddings:
        raise ValueError("Requested training length exceeds model context capacity")
    config = replace(config, pipeline_options=options)
    settings["gpus"] = ids
    settings["model_family"] = adapter.family
    _, identity = fingerprint(replace(config), recipe, protocol=settings)
    spec = {
        "fingerprint": digest(identity),
        "identity": identity,
        "settings": settings,
        "layout": asdict(layout),
        "paths": {
            "model": str(model_path),
            "wiki": str(config.smooth_dataset.resolve()),
            "longalign": str(config.longalign_path.resolve()),
        },
        "seed": config.seed,
    }
    spec = json.loads(json.dumps(spec))
    if root.exists() and any(root.iterdir()) and (not config.resume_run):
        raise ValueError(
            "Output is not empty; choose a new directory or explicitly use --resume-run"
        )
    if config.resume_run:
        if not (root / "pipeline.json").is_file() or read(root / "pipeline.json") != spec:
            raise ValueError("Resume model, data, device or recipe identity mismatch")
    else:
        root.mkdir(parents=True, exist_ok=True)
        atomic_json(root / "pipeline.json", spec)
        summary = json.loads(json.dumps(training_summary(config, layout), default=str))
        atomic_json(root / "resolved_config.json", summary)
    return (root, spec)


def worker_config(root, spec):
    if "moe_recipe" in spec["settings"]:
        raise ValueError("Shortened MoE recipes are retired; start a fresh full-budget run")
    return TrainConfig(
        model_path=Path(spec["paths"]["model"]),
        output_root=root,
        smooth_dataset=Path(spec["paths"]["wiki"]),
        longalign_path=Path(spec["paths"]["longalign"]),
        seed=spec["seed"],
        gpus=",".join(spec["settings"]["gpus"]),
        phase="qat" if "gptq_source" in spec else ("smoke" if spec["settings"]["smoke"] else "all"),
        gptq_source_run=Path(spec["gptq_source"]["root"]) if "gptq_source" in spec else None,
        moe_quality=spec["settings"].get("moe_quality", "baseline"),
        dense_quality=spec["settings"].get("dense_quality", "baseline"),
        strategy="ce_kd",
        model_family=spec["settings"]["model_family"],
        group_size=spec["identity"].get("group", 32),
        pipeline_options=PipelineOptions(**spec["settings"]["options"]),
        qat_frozen_gemm=spec["settings"]["training"].get("frozen_gemm", "chunked"),
        qat_arithmetic=spec["settings"]["training"].get("arithmetic", "qdq"),
        moe_backend=spec["settings"].get("execution", {}).get("moe_backend", "reference"),
    )


def manifest(model, root, identity):
    value = {
        "fingerprint": digest(identity),
        "identity": identity,
        "layout": asdict(ModelLayout.from_config(model.config)),
    }
    atomic_json(root / "manifest.json", value)
    return value


def devices_for(spec):
    return qat_devices(len(spec["settings"]["gpus"]))


def source_model(root, spec, *, live=False):
    model = load_prepared(
        root / "gptq/prepared",
        spec["identity"]["down_bits"],
        group_size=spec["identity"].get("group", 32),
    )
    configure_trainables(model, "frozen")
    place_model(model, devices_for(spec))
    configure_arithmetic(model, spec["settings"]["training"].get("arithmetic", "qdq"))
    if live:
        training_cfg = spec["settings"]["training"]
        attach_transforms(
            model,
            trainable_scales=training_cfg.get("trainable_scales", False),
            trainable_lowrank=training_cfg.get("trainable_lowrank", False),
        )
    if spec["settings"].get("execution", {}).get("moe_backend") == "optimized":
        from twinquant.training.moe.backend import install

        install(model)
    return model.eval()


def training_identity(root, spec, data_identity):
    if "execution" in spec["settings"]:
        data_identity = {**data_identity, "execution": spec["settings"]["execution"]}
    return {
        "source_fingerprint": read(root / "gptq/prepared/manifest.json")["fingerprint"],
        "data": data_identity,
        "config": spec["settings"]["training"],
        "protocol": spec["settings"]["protocol"],
    }


def qat_inputs(root, spec):
    data = load(root / "prepared/data.pt")
    train, valid, identity = selected_blocks(
        data, DataRecipe(**spec["identity"]["recipe"]), spec["settings"]
    )
    return (train, valid, training_identity(root, spec, identity))
