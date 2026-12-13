"""Lightweight observability utilities: wall-clock timing, phase tracing, and rotation diagnostics."""

from __future__ import annotations

"""Low-overhead, durable wall-clock accounting for window training."""

from contextlib import contextmanager
from dataclasses import dataclass
import json
import time

from twinquant.artifacts.io import atomic_json


@dataclass(frozen=True)
class ExecutionOptions:
    """Execution controls which never change the training budget or objective."""

    incremental_prefix: bool = True
    validation_cache: bool = True
    frozen_gemm: str = "chunked"
    moe_backend: str = "reference"

    def __post_init__(self):
        if self.moe_backend not in ("reference", "optimized"):
            raise ValueError("moe_backend must be reference or optimized")
        if self.frozen_gemm not in ("chunked", "full"):
            raise ValueError("frozen_gemm must be chunked or full")


class TrainingTimer:
    def __init__(self, path):
        self.path = path
        self.started = time.perf_counter()
        previous = json.loads(path.read_text()) if path.exists() else {}
        self.previous_seconds = previous.get("wall_seconds", 0.0)
        self.attempt = previous.get("attempt", 0) + 1
        self.windows = previous.get("windows", {})
        self.window = -1
        self.counts = previous.get("counts", {})
        self.extra = {key: previous[key] for key in (
            "cache_builds", "cache_hits", "cache_build_host_seconds"
        ) if key in previous}
        self.previous_cache = dict(self.extra)

    @contextmanager
    def measure(self, name):
        started = time.perf_counter()
        try:
            yield
        finally:
            values = self.windows.setdefault(str(self.window), {})
            values[name] = values.get(name, 0.0) + time.perf_counter() - started

    def write(self, status, **extra):
        from twinquant.training.stages.qat.parallel import writer, active
        if not writer():
            return
        import torch

        elapsed = self.previous_seconds + time.perf_counter() - self.started
        self.extra.update({key: value + self.previous_cache.get(key, 0)
                           if key in ("cache_builds", "cache_hits", "cache_build_host_seconds")
                           else value for key, value in extra.items()})
        accounted = sum(sum(v.values()) for v in self.windows.values())
        atomic_json(self.path, {
            "status": status, "wall_seconds": elapsed,
            "physical_training_devices": 4 if active() else max(1, torch.cuda.device_count()), "windows": self.windows,
            "attempt": self.attempt,
            "other_seconds": max(0.0, elapsed - accounted), "counts": self.counts,
            "peak_allocated_bytes": [torch.cuda.max_memory_allocated(i)
                                     for i in range(torch.cuda.device_count())],
            **self.extra,
        })


# --- Phase tracing (formerly trace.py) ---

"""Optional synchronized phase timing for diagnostic workers only."""

from contextlib import contextmanager, nullcontext
import time

import torch


class StepTrace:
    def __init__(self, devices):
        self.devices = tuple(torch.device(d) for d in devices)
        self.seconds = {}

    def synchronize(self):
        for device in self.devices:
            if device.type == "cuda":
                torch.cuda.synchronize(device)

    @contextmanager
    def measure(self, name):
        self.synchronize()
        started = time.perf_counter()
        try:
            with torch.profiler.record_function(name):
                yield
        finally:
            self.synchronize()
            self.seconds[name] = self.seconds.get(name, 0) + time.perf_counter() - started


def phase(trace, name):
    return trace.measure(name) if trace is not None else nullcontext()


# --- Transform diagnostics (formerly diagnostics.py) ---

"""Read-only diagnostics for learned transforms and optimizer updates."""

import math
import torch
from twinquant.training.modeling.linear import iter_linears


@torch.no_grad()
def polar_statistics(rotation):
    q, a = rotation.Q.detach().double().cpu(), rotation.A.detach().double().cpu()
    alpha = rotation.log_alpha.detach().double().cpu().exp()[0]
    eye = torch.eye(len(q), dtype=q.dtype)
    ell = a.tril(-1) + a.diag().exp().diag()
    s = alpha * ell @ ell.T
    r = q @ s
    inverse = torch.cholesky_solve(eye, ell) @ q.T / alpha
    singular = torch.linalg.svdvals(r)
    unit_norm = eye.norm()
    result = {
        "q_relative_identity": float((q - eye).norm() / unit_norm),
        "s_relative_identity": float((s - eye).norm() / unit_norm),
        "r_relative_identity": float((r - eye).norm() / unit_norm),
        "singular_min": float(singular.min()),
        "singular_max": float(singular.max()),
        "condition": float(singular.max() / singular.min()),
        "q_orthogonality_error": float((q.T @ q - eye).norm() / unit_norm),
        "inverse_error": float((r @ inverse - eye).norm() / unit_norm),
        "log_alpha": float(rotation.log_alpha.detach().cpu()[0]),
    }
    if not all(math.isfinite(v) for v in result.values()):
        raise FloatingPointError("Nonfinite rank transform diagnostic")
    return result


@torch.no_grad()
def rank_update_snapshot(model):
    return {
        name: p.detach().cpu().clone()
        for name, p in model.named_parameters()
        if ".R." in name and p.requires_grad
    }


@torch.no_grad()
def rank_update_report(model, before):
    updates = {}
    for name, parameter in model.named_parameters():
        if name not in before:
            continue
        previous = before[name]
        delta = parameter.detach().cpu() - previous
        updates[name] = {
            "update_norm": float(delta.norm()),
            "relative_update": float(delta.norm() / previous.norm().clamp_min(1e-12)),
            "gradient_norm_after_clip": (
                float(parameter.grad.norm()) if parameter.grad is not None else 0.0
            ),
        }
    return {
        "rank_parameters": updates,
        "transforms": {name: polar_statistics(m.R) for name, m in iter_linears(model)},
    }
