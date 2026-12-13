"""TwinQuant quantization training package (pipeline -> stages -> modeling/moe -> quantization)."""

from importlib import import_module

_EXPORTS = {
    "PipelineOptions": ("twinquant.training.pipeline.options", "PipelineOptions"),
    "TrainConfig": ("twinquant.training.pipeline.config", "TrainConfig"),
    "run_pipeline": ("twinquant.training.pipeline.orchestrator", "run_pipeline"),
    "train_main": ("twinquant.training.pipeline.cli", "train_main"),
}


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod, attr = _EXPORTS[name]
    value = getattr(import_module(mod), attr)
    globals()[name] = value
    return value


__all__ = sorted(_EXPORTS)
