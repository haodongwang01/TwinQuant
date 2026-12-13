"""Subprocess pipeline orchestrator for the 5-stage quantization workflow."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import time

import torch

from twinquant.artifacts.io import atomic_json, read_progress
from twinquant.paths import PROJECT_ROOT
from twinquant.processes import interrupt_on_terminate, stop_worker
from twinquant.training.artifacts.resume import validate_stage_start
from twinquant.training.pipeline.manifest import (
    STAGES,
    artifact_inventory,
    initialize,
    read,
    worker_config,
)
from twinquant.training.pipeline.quality_teacher import ensure_teacher
from twinquant.training.pipeline.result import RunResult
from twinquant.training.pipeline.stages import STAGE_RUNNERS
from twinquant.training.stages.qat import parallel as qat_parallel
from twinquant.training.stages.rotation.distributed import rank


def wait_worker(process, root, stage, started):
    while True:
        try:
            return process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            path = root / ("qat/progress.json" if stage == "train" else "progress.json")
            values = read_progress(path)
            warning = values.get("telemetry_warning")
            if values.get("stage") != ("training" if stage == "train" else stage):
                values = {}
            fields = (
                "completed",
                "total",
                "window",
                "windows",
                "step",
                "steps",
                "estimated_remaining_seconds",
            )
            print(
                json.dumps(
                    {
                        "stage": stage,
                        "elapsed_seconds": round(time.monotonic() - started, 1),
                        **({"telemetry_warning": warning} if warning else {}),
                        **{k: values[k] for k in fields if k in values},
                    }
                ),
                flush=True,
            )


def run_pipeline(config):
    root, spec = initialize(config)
    with interrupt_on_terminate(), (root / ".pipeline.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state_path = root / "pipeline_state.json"
        state = (
            read(state_path)
            if state_path.exists()
            else {"fingerprint": spec["fingerprint"], "stages": {}}
        )
        if state["fingerprint"] != spec["fingerprint"]:
            raise ValueError("Pipeline state identity mismatch")
        env = {
            **os.environ,
            "CUDA_VISIBLE_DEVICES": ",".join(spec["settings"]["gpus"]),
            "PYTHONUNBUFFERED": "1",
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        }
        env.setdefault("OMP_NUM_THREADS", "8")
        (root / "logs").mkdir(exist_ok=True)
        print(f"Native-model pipeline: {root}", flush=True)
        stages = ("train",) if "gptq_source" in spec else STAGES
        if "gptq_source" in spec:
            ensure_teacher(root, spec, env)
        for stage in stages:
            previous = state["stages"].get(stage, {})
            if previous.get("status") == "complete":
                if artifact_inventory(root, previous["artifacts"]) != previous["inventory"]:
                    raise ValueError(f"Committed {stage} artifacts changed or are missing")
                print(f"{stage}: already complete (explicit resume)", flush=True)
                continue
            command = [sys.executable]
            if (stage == "rotate" and len(spec["settings"]["gpus"]) == 2) or (
                stage == "train" and len(spec["settings"]["gpus"]) == 4
            ):
                command += [
                    "-m",
                    "torch.distributed.run",
                    "--standalone",
                    "--nproc_per_node=2",
                    "--module",
                ]
            else:
                command += ["-m"]
            command += [
                "twinquant.training.pipeline.orchestrator",
                "--worker",
                stage,
                "--run-root",
                str(root),
            ]
            state["stages"][stage] = {"status": "running"}
            atomic_json(state_path, state)
            print(f"{stage}: starting; log={root / 'logs' / (stage + '.log')}", flush=True)
            started = time.monotonic()
            with (root / "logs" / f"{stage}.log").open("a") as log:
                process = subprocess.Popen(
                    command,
                    cwd=PROJECT_ROOT,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                try:
                    code = wait_worker(process, root, stage, started)
                except BaseException:
                    stop_worker(process)
                    state["stages"][stage] = {
                        "status": "interrupted",
                        "seconds": time.monotonic() - started,
                    }
                    atomic_json(state_path, state)
                    raise
            if code:
                state["stages"][stage] = {
                    "status": "failed",
                    "return_code": code,
                    "seconds": time.monotonic() - started,
                }
                atomic_json(state_path, state)
                raise RuntimeError(
                    f"{stage} failed (exit {code}); inspect {root / 'logs' / (stage + '.log')}"
                )
            result = read(root / "stages" / f"{stage}.json")
            state["stages"][stage] = {
                **result,
                "status": "complete",
                "seconds": time.monotonic() - started,
                "inventory": artifact_inventory(root, result["artifacts"]),
            }
            atomic_json(state_path, state)
        final = {
            "status": "trained",
            "checkpoint": str(root / "qat/training.pt"),
            "fingerprint": spec["fingerprint"],
            "synthetic_smoke": spec["settings"]["smoke"],
        }
        atomic_json(root / "training_result.json", final)
        print(f"Training finished: {final['checkpoint']}", flush=True)
        return RunResult(0, root, final)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", choices=STAGES, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.run_root.resolve()
    spec = read(root / "pipeline.json")
    validate_stage_start(root, spec, args.worker)
    worker_config(root, spec)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 8)))
    torch.manual_seed(spec["seed"])
    random.seed(spec["seed"])
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    stopped = False

    def request_stop(signum, frame):
        nonlocal stopped
        stopped = True

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, request_stop)
    started = time.monotonic()
    status, error = "failed", None
    try:
        result = STAGE_RUNNERS[args.worker](root, spec, lambda: stopped)
        if stopped:
            raise InterruptedError("Pipeline worker stopped")
        if qat_parallel.active():
            memory = qat_parallel.gather(
                [
                    torch.cuda.max_memory_allocated(i)
                    for i in (2 * qat_parallel.rank(), 2 * qat_parallel.rank() + 1)
                ]
            )
        else:
            memory = [torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]
        if rank() == 0:
            atomic_json(
                root / "stages" / f"{args.worker}.json",
                {**result, "seconds": time.monotonic() - started, "peak_allocated_bytes": memory},
            )
        status = "complete"
    except BaseException as exc:
        status = "interrupted" if isinstance(exc, (InterruptedError, KeyboardInterrupt)) else "failed"
        error = str(exc)
        raise
    finally:
        if rank() == 0:
            atomic_json(
                root / "performance" / (args.worker + "_runtime.json"),
                {
                    "status": status,
                    "seconds": time.monotonic() - started,
                    "error": error,
                    "peak_allocated_bytes": [
                        torch.cuda.max_memory_allocated(i)
                        for i in range(torch.cuda.device_count())
                    ],
                },
            )
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
