"""Public evaluation API, shared with the CLI and worker processes."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any
from twinquant.evaluation.config import EvalConfig


@dataclass(frozen=True)
class EvaluationResult:
    results: dict[str, Any]
    output_path: Path
    metadata_path: Path


def evaluate(config: EvalConfig, *, session=None) -> EvaluationResult:
    from twinquant.evaluation.cli import normalize_eval
    from twinquant.evaluation.harness import run

    config = normalize_eval(config)
    if config.gpus and len(config.gpus.split(",")) > 1 and config.parallel != "layer":
        from twinquant.evaluation.parallel import evaluate_parallel

        return evaluate_parallel(config)
    results = run(config, session=session)
    return EvaluationResult(
        results, config.output_path, config.output_path.with_suffix(".meta.json")
    )
