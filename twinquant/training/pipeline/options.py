"""Complete internal recipe and the small set of public training controls."""

from dataclasses import dataclass, field, fields
import math


# Keep the ordinary CLI focused on knobs exercised by the retained studies.
# Optimizer details, data splits and calibration settings remain in the recipe.
TUNABLE_OPTIONS = ("qat_steps", "qat_kd_weight", "qat_temperature", "rank_spread_weight")


def option(default, description, smoke=None):
    return field(default=default, metadata={"help": description, "smoke": smoke})


@dataclass(frozen=True)
class PipelineOptions:
    wiki_train_blocks: int = option(512, "Available WikiText training blocks", 12)
    longalign_train_blocks: int = option(256, "Available LongAlign training blocks", 4)
    wiki_per_long: int = option(3, "WikiText blocks per LongAlign block")
    rotation_steps: int = option(120, "RTN rotation optimizer steps", 1)
    rotation_length: int = option(4096, "Rotation sequence length", 128)
    rotation_accumulation: int = option(
        2, "Global rotation blocks per update; divisible by GPU count"
    )
    rotation_checkpoint_every: int = option(20, "Rotation checkpoint/diagnostic interval")
    rotation_global_lr: float = option(5e-5, "Global and head rotation learning rate")
    rotation_q_lr: float = option(1e-4, "Rank Q rotation learning rate")
    rotation_s_lr: float = option(2e-4, "Rank S factor learning rate")
    rotation_alpha_lr: float = option(5e-5, "Rank S scalar learning rate")
    rotation_max_grad_norm: float = option(1.0, "Rotation gradient clipping norm")
    rotation_ce_weight: float = option(0.5, "Rotation language-model CE weight")
    rotation_kd_weight: float = option(1.0, "Rotation teacher KL weight")
    rotation_hidden_weight: float = option(0.5, "Rotation hidden reconstruction weight")
    rotation_factor_weight: float = option(0.1, "Rotation factor reconstruction weight")
    rotation_branch_weight: float = option(
        0.0, "Optional rotation branch-output reconstruction weight"
    )
    rotation_branch_tokens: int = option(128, "Sampled tokens for branch reconstruction")
    rotation_temperature: float = option(2.0, "Rotation teacher/student KL temperature")
    rotation_teacher_topk: int = option(64, "Rotation teacher top-k plus other-probability bucket")
    gptq_samples: int = option(32, "Total local-fit and validation calibration blocks", 4)
    gptq_validation_blocks: int = option(8, "Held-out local-fit calibration blocks", 1)
    gptq_length: int = option(1024, "Calibration sequence length", 128)
    gptq_damp: float = option(0.01, "GPTQ Hessian damping")
    gptq_block_size: int = option(128, "GPTQ column processing block size")
    rank_steps: int = option(128, "Total local Q/S learning steps", 2)
    rank_q_only_steps: int = option(96, "Initial Q-only steps", 1)
    rank_batch_tokens: int = option(256, "Local training tokens per step", 32)
    rank_validation_tokens: int = option(128, "Local validation tokens", 32)
    rank_interval: int = option(16, "Local validation interval", 1)
    rank_q_start: float = option(0.02, "Initial local Q step size")
    rank_q_end: float = option(0.002, "Final local Q step size")
    rank_s_lr: float = option(2e-4, "Local S factor learning rate")
    rank_alpha_lr: float = option(5e-5, "Local S scalar learning rate")
    rank_spread_weight: float = option(0.01, "Activation concentration penalty")
    rank_regularization: float = option(0.001, "Local S regularization")
    qat_train_blocks: int = option(128, "Final QAT training blocks", 8)
    qat_validation_blocks: int = option(32, "Final QAT validation blocks", 4)
    qat_length: int = option(3840, "Final QAT sequence length", 128)
    qat_window_size: int = option(4, "Decoder layers updated per window")
    qat_steps: int = option(64, "Optimizer steps per window", 1)
    qat_interval: int = option(16, "Window validation interval", 1)
    qat_accumulation: int = option(2, "Text blocks accumulated per QAT update")
    qat_q_start: float = option(0.002, "Initial QAT Q step size")
    qat_q_end: float = option(0.0002, "Final QAT Q step size")
    qat_s_lr: float = option(2e-5, "QAT S factor learning rate")
    qat_alpha_lr: float = option(5e-6, "QAT S scalar learning rate")
    qat_d_lr: float = option(0.001, "QAT input scale learning rate")
    qat_regularization: float = option(0.001, "QAT transform regularization")
    qat_ce_weight: float = option(1.0, "QAT language-model CE weight")
    qat_kd_weight: float = option(0.1, "QAT full-vocabulary KL weight")
    qat_temperature: float = option(1.0, "QAT distillation temperature")
    qat_loss_chunk_tokens: int = option(128, "Token chunk size for full-vocabulary CE/KL")
    qat_minimum_nll_gain: float = option(0.001, "Required WikiText NLL improvement")
    qat_maximum_block_regression: float = option(0.03, "Maximum validation block NLL increase")
    qat_maximum_longalign_increase: float = option(0.01, "Maximum LongAlign NLL increase")

    @classmethod
    def preset(cls, phase="all", smoke_length=128):
        if phase not in ("all", "smoke", "qat"):
            raise ValueError("Training phase must be all, smoke or qat")
        if phase in ("all", "qat"):
            return cls()
        values = {
            f.name: f.metadata["smoke"] for f in fields(cls) if f.metadata["smoke"] is not None
        }
        values.update(
            rotation_length=smoke_length,
            gptq_length=min(smoke_length, 1024),
            qat_length=smoke_length,
        )
        return cls(**values)

    @property
    def block_length(self):
        return max(self.rotation_length, self.gptq_length, self.qat_length)

    def validate(self, gpu_count=1):
        zero_allowed = {"rotation_steps", "rank_q_only_steps"}
        for f in fields(self):
            value = getattr(self, f.name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{f.name} must be finite and nonnegative")
            if f.type is int and (
                type(value) is not int or (value == 0 and f.name not in zero_allowed)
            ):
                raise ValueError(f"{f.name} must be a positive integer")
        for name in (
            "rotation_temperature",
            "qat_temperature",
            "rotation_max_grad_norm",
            "gptq_damp",
            "rank_q_start",
            "rank_q_end",
            "rank_s_lr",
            "rank_alpha_lr",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if min(self.rotation_length, self.gptq_length, self.qat_length) < 2:
            raise ValueError("Sequence lengths must contain at least two tokens")
        if self.rotation_accumulation % gpu_count:
            raise ValueError("rotation_accumulation must be divisible by GPU count")
        if not 0 < self.gptq_validation_blocks < self.gptq_samples:
            raise ValueError("GPTQ needs both fitting and validation calibration blocks")
        if self.rank_q_only_steps > self.rank_steps:
            raise ValueError("rank_q_only_steps exceeds rank_steps")
        if self.qat_ce_weight + self.qat_kd_weight <= 0:
            raise ValueError("At least one QAT objective must be enabled")
        if (
            sum(
                getattr(self, "rotation_" + n + "_weight")
                for n in ("ce", "kd", "hidden", "factor", "branch")
            )
            <= 0
        ):
            raise ValueError("At least one rotation objective must be enabled")

        def indices(count):
            out = []
            for i in range(count):
                cycle, slot = divmod(i, self.wiki_per_long + 1)
                out.append(
                    self.wiki_train_blocks + cycle % self.longalign_train_blocks
                    if slot == self.wiki_per_long
                    else (cycle * self.wiki_per_long + slot) % self.wiki_train_blocks
                )
            return out

        for count in (self.gptq_samples, self.qat_train_blocks + self.qat_validation_blocks):
            if len(set(indices(count))) != count:
                raise ValueError("Insufficient distinct source blocks for the requested data split")
        valid = indices(self.qat_train_blocks + self.qat_validation_blocks)[self.qat_train_blocks :]
        if not any(i < self.wiki_train_blocks for i in valid) or not any(
            i >= self.wiki_train_blocks for i in valid
        ):
            raise ValueError("QAT validation must include both WikiText and LongAlign")
        return self


def resolve_options(config):
    """Resolve the complete current recipe without legacy configuration overrides."""
    return config.options.validate()
