"""Centralized dense and MoE quality recipes."""

from __future__ import annotations

from dataclasses import replace

QUALITY_RECIPES = (
    "baseline",
    "route",
    "margin",
    "combined",
    "route_half",
    "margin_half",
    "combined_half",
    "margin_nll",
    "margin_t1_nll",
    "margin_t1_low_kd_nll",
    "kd_t1_nll",
)
QUALITY_DEFAULTS = {
    "router_weight": 0.0,
    "moe_output_weight": 0.0,
    "margin_weight": 0.0,
    "quality_guard": False,
}

DENSE_QUALITY_RECIPES = ("baseline", "fidelity", "gs64_scales", "gs64_full")
DENSE_QUALITY_CHOICES = ("auto", *DENSE_QUALITY_RECIPES)
DENSE_TRAINING_DEFAULTS = {
    "selection_metric": "wikitext_nll",
    "minimum_kl_gain": 1e-4,
    "maximum_wikitext_increase": None,
    "trainable_scales": False,
    "scale_lr": 1e-4,
    "trainable_lowrank": False,
    "lowrank_lr": 5e-5,
    "lowrank_regularization": 1e-3,
    "second_pass_steps": 0,
    "second_pass_lr_scale": 0.5,
}


def resolve_dense_quality(
    name: str,
    *,
    group_size: int,
    model_family: str = "auto",
    moe_quality: str = "baseline",
    gptq_source_run=None,
) -> str:
    """Resolve 'auto' to gs64_full for dense GS64 runs and baseline otherwise."""
    if name == "auto":
        if (
            group_size == 64
            and model_family != "qwen3_moe"
            and moe_quality == "baseline"
            and gptq_source_run is None
        ):
            return "gs64_full"
        return "baseline"
    if name not in DENSE_QUALITY_RECIPES:
        raise ValueError(f"Unknown dense quality recipe: {name}")
    return name


def dense_quality_settings(name: str, *, phase: str = "all") -> dict:
    """Dense quality presets for GS64/GS32 zero-shot and PPL fidelity."""
    if name not in DENSE_QUALITY_RECIPES:
        raise ValueError(f"Unknown dense quality recipe: {name}")
    if name == "baseline":
        return {"options": {}, "training": {}, "gptq": {}}
    smoke = phase == "smoke"
    options = {
        "wiki_per_long": 1,
        "qat_ce_weight": 0.2,
        "qat_kd_weight": 1.0,
        "qat_temperature": 1.0,
        **({"longalign_train_blocks": 8} if smoke else {"qat_steps": 96}),
    }
    training = {
        "margin_weight": 0.1,
        "quality_guard": True,
        "selection_metric": "teacher_kl",
        "minimum_kl_gain": 1e-4,
        "maximum_wikitext_increase": 0.02,
        "maximum_longalign_increase": 0.02,
    }
    gptq = {}
    if name in ("gs64_scales", "gs64_full"):
        if not smoke:
            options.update(gptq_samples=64, gptq_validation_blocks=16)
        gptq.update(clip_grid=16, pre_gptq_smooth=True, smooth_alpha=0.5)
        training.update(trainable_scales=True, scale_lr=1e-4)
    if name == "gs64_full":
        training.update(
            trainable_lowrank=True,
            lowrank_lr=5e-5,
            lowrank_regularization=1e-3,
            second_pass_steps=1 if smoke else 32,
            second_pass_lr_scale=0.5,
        )
    return {"options": options, "training": training, "gptq": gptq}


def quality_settings(name: str) -> dict:
    """Fixed MoE quality presets keep scalar experimental details out of the CLI."""
    if name not in QUALITY_RECIPES:
        raise ValueError(f"Unknown MoE quality recipe: {name}")
    if name == "baseline":
        return {}
    if name in ("margin_t1_nll", "margin_t1_low_kd_nll", "kd_t1_nll"):
        values = {**quality_settings("margin"), "temperature": 1.0, "quality_guard": False}
        if name == "margin_t1_low_kd_nll":
            values["kl_weight"] = 0.1
        elif name == "kd_t1_nll":
            values["margin_weight"] = 0.0
        return values
    scale = 0.5 if name.endswith("_half") else 1.0
    values = {"quality_guard": not name.endswith("_nll")}
    name = name.removesuffix("_half").removesuffix("_nll")
    if name in ("route", "combined"):
        values.update(router_weight=0.05 * scale, moe_output_weight=0.10 * scale)
    if name in ("margin", "combined"):
        values.update(kl_weight=0.1 + 0.2 * scale, temperature=2.0, margin_weight=0.05 * scale)
    return values


def recipe(config, name: str):
    """Apply a named MoE quality preset to a TransformTrainingConfig."""
    values = quality_settings(name)
    return replace(config, **values) if values else config
