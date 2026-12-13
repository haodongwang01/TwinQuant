"""Configuration dataclass for windowed QAT."""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class TransformTrainingConfig:
    window_size: int = 4
    steps: int = 64
    interval: int = 16
    accumulation: int = 2
    q_start: float = 0.002
    q_end: float = 0.0002
    s_lr: float = 2e-5
    alpha_lr: float = 5e-6
    d_lr: float = 1e-3
    regularization: float = 1e-3
    minimum_nll_gain: float = 1e-4
    maximum_block_regression: float = 0.03
    ce_weight: float = 0.5
    kl_weight: float = 1.0
    temperature: float = 2.0
    teacher_mode: str = "topk"
    loss_chunk_tokens: int = 128
    frozen_gemm: str = "chunked"
    arithmetic: str = "qdq"
    maximum_longalign_increase: float | None = None
    router_weight: float = 0.0
    moe_output_weight: float = 0.0
    margin_weight: float = 0.0
    quality_guard: bool = False
    selection_metric: str = "wikitext_nll"
    minimum_kl_gain: float = 1e-4
    maximum_wikitext_increase: float | None = None
    trainable_scales: bool = False
    scale_lr: float = 1e-4
    trainable_lowrank: bool = False
    lowrank_lr: float = 5e-5
    lowrank_regularization: float = 1e-3
    second_pass_steps: int = 0
    second_pass_lr_scale: float = 0.5
    choice_start: float = 0.05
    choice_end: float = 0.25
    choice_warmup: int = 32

    def __post_init__(self):
        if self.frozen_gemm not in ("chunked", "full"):
            raise ValueError("frozen_gemm must be chunked or full")
        if self.arithmetic not in ("qdq", "integer"):
            raise ValueError("QAT arithmetic must be qdq or integer")
        if self.arithmetic == "integer" and self.frozen_gemm != "chunked":
            raise ValueError("frozen_gemm only applies to QDQ arithmetic")
        if (
            min(
                self.window_size,
                self.steps,
                self.interval,
                self.accumulation,
                self.loss_chunk_tokens,
            )
            < 1
        ):
            raise ValueError("Training sizes must be positive")
        if any(
            not math.isfinite(v) or v < 0
            for v in (
                self.q_start,
                self.q_end,
                self.s_lr,
                self.alpha_lr,
                self.d_lr,
                self.regularization,
                self.minimum_nll_gain,
                self.maximum_block_regression,
                self.ce_weight,
                self.kl_weight,
                self.router_weight,
                self.moe_output_weight,
                self.margin_weight,
                self.minimum_kl_gain,
                self.scale_lr,
                self.lowrank_lr,
                self.lowrank_regularization,
            )
        ):
            raise ValueError("Training rates and limits must be finite and nonnegative")
        if self.selection_metric not in ("wikitext_nll", "teacher_kl"):
            raise ValueError("selection_metric must be wikitext_nll or teacher_kl")
        if self.maximum_wikitext_increase is not None and (
            not math.isfinite(self.maximum_wikitext_increase)
            or self.maximum_wikitext_increase < 0
        ):
            raise ValueError("Invalid WikiText validation limit")
        if self.second_pass_steps < 0 or not math.isfinite(self.second_pass_lr_scale) or self.second_pass_lr_scale <= 0:
            raise ValueError("Invalid second-pass QAT configuration")
        if (
            not math.isfinite(self.temperature)
            or self.temperature <= 0
            or self.ce_weight + self.kl_weight <= 0
            or self.teacher_mode not in ("topk", "full")
        ):
            raise ValueError("Invalid distillation objective")
        if self.maximum_longalign_increase is not None and (
            not math.isfinite(self.maximum_longalign_increase)
            or self.maximum_longalign_increase < 0
        ):
            raise ValueError("Invalid LongAlign validation limit")
        if self.choice_warmup < 1 or any(
            not math.isfinite(v) or v <= 0 for v in (self.choice_start, self.choice_end)
        ):
            raise ValueError("Choice weights must be finite and positive from the first step")
