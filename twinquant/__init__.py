"""Independent training, export and evaluation APIs with lazy imports."""
from importlib import import_module

_CONFIGS = {
    "TrainConfig": "twinquant.training.pipeline.config",
    "PipelineOptions": "twinquant.training.pipeline.options",
    "EvalConfig": "twinquant.evaluation.config",
    "ExportConfig": "twinquant.exporting.config",
}

def __getattr__(name):
    if name not in _CONFIGS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(_CONFIGS[name]), name)
    globals()[name] = value
    return value

def train(config):
    """Run fresh training or resume a single-GPU run; stop after QAT."""
    from twinquant.training.pipeline.orchestrator import run_pipeline
    return run_pipeline(config)

def export_model(config):
    """Export a completed training run to a standalone integer deployment."""
    from twinquant.exporting.api import export_model as run
    return run(config)

def evaluate(config):
    """Evaluate original HF weights or a standalone integer deployment."""
    from twinquant.evaluation import evaluate as run
    return run(config)

__all__ = [*_CONFIGS, "train", "export_model", "evaluate"]
