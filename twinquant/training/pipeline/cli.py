"""Training CLI; inspecting configuration does not import PyTorch."""

from __future__ import annotations

import argparse
from dataclasses import fields, replace
import json
import os
from pathlib import Path
import sys

from twinquant.adapters import resolve_adapter
from twinquant.adapters.config import model_config
from twinquant.training.pipeline.config import DEFAULT_TRAIN_OUTPUT, TrainConfig, training_summary
from twinquant.training.pipeline.options import PipelineOptions, TUNABLE_OPTIONS
from twinquant.training.pipeline.recipes import (
    DENSE_QUALITY_CHOICES,
    QUALITY_RECIPES,
    dense_quality_settings,
    resolve_dense_quality,
)


def scalar(kind):
    def parse(value):
        return None if value == "auto" else kind(value)

    return parse


def train_parser():
    p = argparse.ArgumentParser(
        description="Qwen/Llama SVD, GPTQ and CE/KD training", allow_abbrev=False
    )
    p.add_argument("--model-path", type=Path, required=True)
    p.add_argument("--output-root", type=Path, default=DEFAULT_TRAIN_OUTPUT)
    p.add_argument(
        "--gpus",
        default="auto",
        help="One/two physical GPUs, or four for MoE source-QAT; auto uses the model profile",
    )
    p.add_argument("--smooth-dataset", type=Path, default=Path("/public/datasets/WikiText2"))
    p.add_argument(
        "--longalign-path",
        type=Path,
        default=Path("/public/datasets/LongAlign-10k/long.jsonl"),
    )
    p.add_argument(
        "--group-size",
        type=int,
        choices=(32, 64),
        default=32,
        help="Shared weight/input/hidden quantization group size; GS64 is dense-only",
    )
    p.add_argument("--phase", choices=("all", "smoke", "qat"), default="all")
    p.add_argument(
        "--gptq-source-run", type=Path, help="Completed GPTQ run used read-only for fresh QAT"
    )
    p.add_argument("--moe-quality", choices=QUALITY_RECIPES, default="baseline")
    p.add_argument(
        "--dense-quality",
        choices=DENSE_QUALITY_CHOICES,
        default="auto",
        help="Dense quality recipe: auto (gs64_full for GS64, baseline for GS32), baseline, fidelity, gs64_scales, or gs64_full",
    )
    p.add_argument(
        "--moe-backend",
        choices=("reference", "optimized"),
        default="reference",
        help="MoE execution backend; training budget and objectives are unchanged",
    )
    p.add_argument(
        "--resume-run",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Resume this single-GPU run; dual-GPU training always starts fresh",
    )
    p.add_argument("--print-config", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument(
        "--qat-frozen-gemm",
        choices=("chunked", "full"),
        default="chunked",
        help="Residual GEMM in the frozen training suffix; full is experimental",
    )
    p.add_argument(
        "--qat-arithmetic",
        choices=("qdq", "integer"),
        default="qdq",
        help="Final QAT forward: training QDQ or deployment integer arithmetic (SM90)",
    )
    tuning = p.add_argument_group(
        "training controls", "Other settings use the fixed internal recipe"
    )
    recipe_fields = {f.name: f for f in fields(PipelineOptions)}
    for name in TUNABLE_OPTIONS:
        f = recipe_fields[name]
        hint = f.metadata["help"] + f"; full={f.default}"
        if f.metadata["smoke"] is not None:
            hint += f", smoke={f.metadata['smoke']}"
        tuning.add_argument(
            "--" + name.replace("_", "-"),
            type=scalar(f.type),
            default=None,
            help=hint + " (auto selects the phase default)",
        )
    return p


def resolve_train(args):
    if (args.model_path / "twinquant.json").exists():
        raise ValueError(
            "Training starts from original HF weights; deployments cannot resume training"
        )
    hf = model_config(args.model_path)
    adapter = resolve_adapter(hf)
    layout = adapter.layout(hf)
    resolved_dense = resolve_dense_quality(
        args.dense_quality,
        group_size=args.group_size,
        model_family=adapter.family,
        moe_quality=args.moe_quality,
        gptq_source_run=args.gptq_source_run,
    )
    options = PipelineOptions.preset(args.phase)
    if args.phase == "qat" and args.gptq_source_run is not None:
        source_spec = json.loads((args.gptq_source_run / "pipeline.json").read_text())
        options = PipelineOptions(**source_spec["settings"]["options"])
    if resolved_dense != "baseline":
        if adapter.family == "qwen3_moe":
            raise ValueError("Dense quality recipes support dense Qwen/Llama models only")
        dense_overrides = dense_quality_settings(resolved_dense, phase=args.phase)["options"]
        options = replace(options, **dense_overrides)
    if args.moe_backend == "optimized" and adapter.family != "qwen3_moe":
        raise ValueError("The optimized MoE backend requires qwen3_moe")
    overrides = {
        name: getattr(args, name)
        for name in TUNABLE_OPTIONS
        if getattr(args, name) is not None
    }
    options = replace(options, **overrides)

    gpus = (
        args.gpus
        if args.gpus != "auto"
        else os.environ.get("CUDA_VISIBLE_DEVICES")
        or ("0,1" if layout.depth >= 64 or adapter.family == "qwen3_moe" else "0")
    )
    ids = gpus.split(",")
    if (
        len(ids) not in (1, 2, 4)
        or len(set(ids)) != len(ids)
        or any((not x.isdecimal() for x in ids))
    ):
        raise ValueError("gpus must contain one, two or four distinct integer IDs")
    if len(ids) == 4 and (args.phase != "qat" or adapter.family != "qwen3_moe"):
        raise ValueError("Four GPUs are supported only for MoE --phase qat")
    if layout.depth >= 64 and len(ids) != 2:
        raise ValueError("The 32B profile requires two GPUs")
    if adapter.family == "qwen3_moe" and layout.experts >= 128 and len(ids) not in (2, 4):
        raise ValueError("Qwen3-30B-A3B training requires two GPUs")
    options.validate(min(len(ids), 2))
    if options.block_length > getattr(hf, "max_position_embeddings", options.block_length):
        raise ValueError("Requested training length exceeds model context capacity")
    config = TrainConfig(
        model_path=args.model_path,
        output_root=args.output_root,
        model_family=adapter.family,
        smooth_dataset=args.smooth_dataset,
        longalign_path=args.longalign_path,
        phase=args.phase,
        strategy="ce_kd",
        gpus=gpus,
        resume_run=args.resume_run,
        pipeline_options=options,
        qat_frozen_gemm=args.qat_frozen_gemm,
        qat_arithmetic=args.qat_arithmetic,
        moe_backend=args.moe_backend,
        gptq_source_run=args.gptq_source_run,
        moe_quality=args.moe_quality,
        dense_quality=resolved_dense,
        group_size=args.group_size,
    )
    return (config, training_summary(config, layout, public_only=True))


def train_main(argv=None):
    values = list(sys.argv[1:] if argv is None else argv)
    p = train_parser()
    args = p.parse_args(values)
    try:
        config, summary = resolve_train(args)
    except (ValueError, FileNotFoundError) as error:
        p.error(str(error))
    print(json.dumps(summary, indent=2, default=str), flush=True)
    if args.print_config:
        return 0
    from twinquant import train

    return train(config).return_code
