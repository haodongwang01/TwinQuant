"""Durable, bounded GPU pilots and conservative full-budget promotion gates."""

import argparse
import fcntl
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from twinquant.artifacts.io import atomic_json
from twinquant.processes import stop_worker
from tests.workers.common import BASELINE_SECONDS, read, source_digest

BUDGET_SECONDS = 12 * 3600
HISTORICAL = {"data": 192.691, "svd": 611.215, "rotate": 39998.126,
              "gptq": 9353.983, "train": 87164.554, "export": 539.296}


def device_identity():
    import torch

    result = []
    for index in range(torch.cuda.device_count()):
        properties = torch.cuda.get_device_properties(index)
        result.append({"uuid": str(properties.uuid), "name": properties.name,
                       "capability": [properties.major, properties.minor],
                       "total_memory": properties.total_memory})
    return result


def forecast(measured):
    """Unmeasured work is never credited with a speculative speedup."""
    stages = {}
    for name, previous in HISTORICAL.items():
        value = measured.get(name)
        if value is None:
            stages[name] = {"seconds": previous, "basis": "historical_unmeasured"}
            continue
        samples = value.get("samples", [])
        if len(samples) < 3 or any(not math.isfinite(x) or x <= 0 for x in samples):
            raise ValueError("Stage estimates require at least three positive finite measurements")
        units, setup = value.get("units"), value.get("setup_seconds", 0)
        if (units is None or not math.isfinite(units) or units <= 0
                or not math.isfinite(setup) or setup < 0):
            raise ValueError("Invalid stage work or setup cost")
        stages[name] = {"seconds": 1.1 * (max(samples) * units + setup),
                        "basis": "maximum_measured_plus_ten_percent"}
    total = sum(s["seconds"] for s in stages.values())
    return {"stages": stages, "estimated_seconds": total,
            "estimated_speedup": BASELINE_SECONDS / total,
            "performance_passed": total <= BASELINE_SECONDS / 3,
            "whole_pipeline_speedup": None}


class PilotBudget:
    def __init__(self, folder, limit=BUDGET_SECONDS):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.path = self.folder / "pilot_budget.json"
        self.limit = min(float(limit), BUDGET_SECONDS)

    def run(self, name, command, *, timeout=None):
        with (self.folder / ".pilot.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            state = read(self.path) if self.path.exists() else {"charged_seconds": 0, "jobs": []}
            if state.get("active_child"):
                raise RuntimeError("An unfinished pilot must be reconciled before another GPU job")
            remaining = self.limit - state["charged_seconds"]
            if remaining <= 0:
                raise TimeoutError("The cumulative 12-hour GPU pilot budget is exhausted")
            duration = min(remaining, float(timeout) if timeout is not None else remaining)
            if duration <= 0:
                raise ValueError("Pilot timeout must be positive")
            began, charged = time.monotonic(), state["charged_seconds"]
            row = {"name": name, "command": command, "started_at": time.time(),
                   "source_sha256": source_digest(), "status": "running"}
            state["jobs"].append(row)
            state.update(limit_seconds=self.limit, supervisor_pid=os.getpid())
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": "0,1", "OMP_NUM_THREADS": "8",
                   "CUBLAS_WORKSPACE_CONFIG": ":4096:8", "PYTHONUNBUFFERED": "1",
                   "TWINQUANT_PILOT_DEADLINE": str(time.time() + duration)}
            with (self.folder / (name + ".log")).open("a") as log:
                child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                         env=env, start_new_session=True)
                state["active_child"] = child.pid
                atomic_json(self.path, state)
                try:
                    while child.poll() is None:
                        elapsed = time.monotonic() - began
                        if elapsed >= duration:
                            raise TimeoutError("Pilot deadline reached")
                        state.update(charged_seconds=charged + elapsed, updated_at=time.time())
                        atomic_json(self.path, state)
                        try:
                            child.wait(timeout=min(10, duration - elapsed))
                        except subprocess.TimeoutExpired:
                            pass
                    row["returncode"] = child.returncode
                    row["status"] = "complete" if child.returncode == 0 else "failed"
                except BaseException as error:
                    remaining = max(0, self.limit - charged - (time.monotonic() - began))
                    stop_worker(child, grace_seconds=min(30, remaining))
                    row.update(status="interrupted", reason=f"{type(error).__name__}: {error}")
                    raise
                finally:
                    row["seconds"] = time.monotonic() - began
                    row["source_sha256_after"] = source_digest()
                    state.update(active_child=None, charged_seconds=charged + row["seconds"],
                                 updated_at=time.time())
                    atomic_json(self.path, state)
            return child.returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=Path("results/qwen3_moe_acceleration"))
    parser.add_argument("--name", required=True)
    parser.add_argument("--timeout", type=float)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("A pilot command is required")
    def interrupted(signum, frame):
        raise InterruptedError(f"Pilot interrupted by signal {signum}")
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, interrupted)
    sys.exit(PilotBudget(args.output_root).run(args.name, command, timeout=args.timeout))


if __name__ == "__main__":
    main()
