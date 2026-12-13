"""Fresh training and single-GPU resume configuration."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path

from twinquant.paths import DEFAULT_MODEL, PROJECT_ROOT
from twinquant.training.artifacts.resume import validate_run_resume
from twinquant.training.pipeline.options import PipelineOptions, TUNABLE_OPTIONS, resolve_options
from twinquant.training.pipeline.recipes import (
    DENSE_QUALITY_CHOICES,
    DENSE_QUALITY_RECIPES,
    DENSE_TRAINING_DEFAULTS,
    QUALITY_DEFAULTS,
    QUALITY_RECIPES,
    dense_quality_settings,
    quality_settings,
    resolve_dense_quality,
)

DEFAULT_TRAIN_OUTPUT = PROJECT_ROOT / "runs"


@dataclass(frozen=True)
class TrainConfig:
    """Configuration for fresh CE/KD training and single-GPU resume."""

    output_root: Path = DEFAULT_TRAIN_OUTPUT
    model_path: Path = DEFAULT_MODEL
    phase: str = "all"
    smooth_dataset: Path = Path("/public/datasets/WikiText2")
    longalign_path: Path = Path("/public/datasets/LongAlign-10k/long.jsonl")
    seed: int = 0
    strategy: str = "ce_kd"
    gpus: str | None = None
    resume_run: bool = False
    smoke_length: int = 128
    model_family: str = "auto"
    pipeline_options: PipelineOptions | None = None
    rotation_checkpoint: Path | None = None
    qat_frozen_gemm: str = "chunked"
    qat_arithmetic: str = "qdq"
    moe_backend: str = "reference"
    gptq_source_run: Path | None = None
    moe_quality: str = "baseline"
    dense_quality: str = "auto"
    group_size: int = 32

    def __post_init__(self):
        from twinquant.kernels.layout import validate_group_size

        validate_group_size(self.group_size)
        if self.group_size == 64 and self.model_family == "qwen3_moe":
            raise ValueError("GS64 currently supports dense Qwen/Llama models only")
        if self.moe_quality not in QUALITY_RECIPES:
            raise ValueError("Unknown MoE quality recipe")
        resolved_dense = resolve_dense_quality(
            self.dense_quality,
            group_size=self.group_size,
            model_family=self.model_family,
            moe_quality=self.moe_quality,
            gptq_source_run=self.gptq_source_run,
        )
        object.__setattr__(self, "dense_quality", resolved_dense)
        if self.dense_quality != "baseline" and self.model_family == "qwen3_moe":
            raise ValueError("Dense quality recipes support dense Qwen/Llama models only")
        if self.dense_quality != "baseline" and self.moe_quality != "baseline":
            raise ValueError("Cannot combine dense_quality and moe_quality recipes")
        if (self.phase == "qat") != (self.gptq_source_run is not None):
            raise ValueError("--phase qat requires --gptq-source-run and vice versa")
        if self.gptq_source_run is not None and self.resume_run:
            raise ValueError("Source-QAT starts a fresh optimizer; resume is unsupported")
        if self.moe_quality != "baseline" and self.phase != "qat":
            raise ValueError("MoE quality experiments require --phase qat")
        if self.resume_run or self.rotation_checkpoint:
            validate_run_resume(self.output_root, self.gpus)
        if self.moe_backend not in ("reference", "optimized"):
            raise ValueError("moe_backend must be reference or optimized")
        if self.moe_backend == "optimized" and self.model_family not in ("auto", "qwen3_moe"):
            raise ValueError("The optimized MoE backend requires qwen3_moe")
        if self.qat_frozen_gemm not in ("chunked", "full"):
            raise ValueError("qat_frozen_gemm must be chunked or full")
        if self.qat_arithmetic not in ("qdq", "integer"):
            raise ValueError("qat_arithmetic must be qdq or integer")
        if self.qat_arithmetic == "integer" and self.qat_frozen_gemm != "chunked":
            raise ValueError("qat_frozen_gemm only applies to QDQ arithmetic")
        if self.strategy != "ce_kd":
            raise ValueError("Only the current ce_kd training pipeline is supported")

    @property
    def options(self):
        if self.pipeline_options is not None:
            return self.pipeline_options
        if self.gptq_source_run is not None:
            spec = json.loads((Path(self.gptq_source_run) / "pipeline.json").read_text())
            return PipelineOptions(**spec["settings"]["options"])
        base = PipelineOptions.preset(self.phase, self.smoke_length)
        if self.dense_quality != "baseline":
            overrides = dense_quality_settings(self.dense_quality, phase=self.phase)["options"]
            return replace(base, **overrides)
        return base


def training_summary(config, layout, *, public_only=False):
    """Compact console view; saved runs retain the complete resolved recipe."""
    options = resolve_options(config)
    result = {
        name: getattr(config, name)
        for name in (
            "model_path",
            "model_family",
            "output_root",
            "smooth_dataset",
            "longalign_path",
            "seed",
            "phase",
            "smoke_length",
            "strategy",
            "gpus",
            "resume_run",
            "qat_frozen_gemm",
            "qat_arithmetic",
            "moe_backend",
            "gptq_source_run",
            "moe_quality",
            "dense_quality",
        )
    }
    if config.output_root == DEFAULT_TRAIN_OUTPUT:
        result["output_root"] = "auto: unique timestamped run directory"
    result.update(
        format=2,
        quantization={
            "weight_bits": 4,
            "activation_bits": 4,
            "down_bits": 8,
            "rank": 64,
            "group_size": config.group_size,
        },
        layout=asdict(layout),
        options=asdict(options),
        data_block_length=options.block_length,
        gptq_training_blocks=options.gptq_samples - options.gptq_validation_blocks,
    )
    if config.gptq_source_run is not None:
        result["qat_objective"] = {
            "ce_weight": options.qat_ce_weight,
            "kl_weight": options.qat_kd_weight,
            "temperature": options.qat_temperature,
            **quality_settings(config.moe_quality),
        }
    if public_only:
        result["options"] = {name: result["options"][name] for name in TUNABLE_OPTIONS}
        for name in (
            "format",
            "seed",
            "smoke_length",
            "strategy",
            "layout",
            "data_block_length",
            "gptq_training_blocks",
        ):
            result.pop(name)
    return result
