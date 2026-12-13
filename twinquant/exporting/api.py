"""Explicit deployment export with an isolated CUDA worker."""

from dataclasses import dataclass
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

from twinquant.paths import PROJECT_ROOT
from twinquant.processes import interrupt_on_terminate, stop_worker
from twinquant.exporting.config import ExportConfig, resolve_export


@dataclass(frozen=True)
class ExportResult:
    return_code: int
    output_root: Path
    final_result: dict


def export_model(config: ExportConfig) -> ExportResult:
    config = resolve_export(config)
    root = config.run_root
    if not (root / "qat/training.pt").is_file():
        raise ValueError("Export requires the completed QAT checkpoint")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": config.gpus, "PYTHONUNBUFFERED": "1",
           "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}
    env.setdefault("OMP_NUM_THREADS", "8")
    command = [sys.executable, "-m", "twinquant.exporting.worker", "--run-root", str(root)]
    with interrupt_on_terminate(), (root / ".pipeline.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (root / "logs").mkdir(exist_ok=True)
        print(f"Export starting; log={root / 'logs/export.log'}", flush=True)
        with (root / "logs/export.log").open("a") as log:
            process = subprocess.Popen(command, cwd=PROJECT_ROOT, env=env,
                                       stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                code = process.wait()
            except BaseException:
                stop_worker(process)
                raise
        if code:
            raise RuntimeError(f"Export failed (exit {code}); inspect {root / 'logs/export.log'}")
        result = json.loads((config.output_root / "final_result.json").read_text())
    print(f"Export finished: {config.output_root}", flush=True)
    return ExportResult(0, config.output_root, result)
