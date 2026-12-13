"""Pure full-budget timing forecasts and evidence validation; never launches jobs."""

import hashlib
import math
from pathlib import Path
from tests.workers.moe_acceleration import HISTORICAL, device_identity
from tests.workers.common import BASELINE_SECONDS, read, source_digest


def duration(row):
    value = row["seconds"]
    if not math.isfinite(value) or value <= 0:
        raise ValueError("Measurements must be positive and finite")
    return value


def maximum(rows):
    values = [duration(row) for row in rows]
    if len(values) < 3:
        raise ValueError("At least three complete positive finite timings are required")
    return max(values)


def full_forecast(rotation, qat, historical_qat, auxiliary):
    """Credit only measured full work; retain historical unmeasured overheads."""
    for report, mode in ((rotation, "rotation"), (qat, "qat")):
        if (report.get("scope") != "full_loss_diagnostic" or report.get("mode") != mode
                or report.get("status") != "complete" or report.get("world_size") != 2):
            raise ValueError("Full-model two-GPU completed reports are required")
        if not math.isfinite(report["setup_seconds"]) or report["setup_seconds"] < 0:
            raise ValueError("Invalid initialization time")
    if rotation.get("block_length") != 4096 or rotation.get("accumulation") != 2:
        raise ValueError("Rotation workload changed")
    config = qat["config"]
    required = {"steps": 64, "accumulation": 2, "window_size": 4, "interval": 16,
                "ce_weight": 1, "kl_weight": 0.1, "temperature": 1,
                "teacher_mode": "full", "arithmetic": "qdq", "frozen_gemm": "chunked"}
    if qat.get("training_tokens") != 3840 or any(config.get(k) != v for k, v in required.items()):
        raise ValueError("QAT workload or objective changed")
    windows = {row["start"]: row for row in qat["windows"]}
    if len(qat["windows"]) != 12 or set(windows) != set(range(0, 48, 4)):
        raise ValueError("Timing coverage must include all twelve QAT windows")
    stages = {name: {"seconds": value, "basis": "historical_unmeasured"}
              for name, value in HISTORICAL.items()}
    counts = {"diagnostics": 7, "checkpoints": 6, "finalization": 1}
    if (auxiliary.get("scope") != "full_rotation_auxiliary"
            or auxiliary.get("status") != "complete" or auxiliary.get("world_size") != 2
            or auxiliary.get("workload") != counts or not auxiliary.get("replayed_update_exact")):
        raise ValueError("Complete real rotation auxiliary measurements are required")
    auxiliary_maxima = {name: maximum(auxiliary[name]) for name in counts}
    auxiliary_seconds = sum(counts[name] * value for name, value in auxiliary_maxima.items())
    rotation_step = maximum(rotation["steps"])
    stages["rotate"] = {"seconds": 1.1 * (rotation["setup_seconds"] + 120 * rotation_step + auxiliary_seconds),
                         "step_seconds": rotation_step, "setup_seconds": rotation["setup_seconds"],
                         "auxiliary_maxima": auxiliary_maxima, "auxiliary_seconds": auxiliary_seconds,
                         "basis": "complete_step_and_auxiliary_maxima_plus_ten_percent"}
    costs = {}
    for start, row in windows.items():
        key = str(start // 4)
        previous = historical_qat["windows"][key]
        updates = row["steps"]
        if [step["step"] for step in updates] != list(range(1, len(updates) + 1)):
            raise ValueError("Continuous QAT updates from the same starting state are required")
        if not updates[0].get("gradient_alignment"):
            raise ValueError("The original first-step diagnostic must be measured")
        steady = maximum([step for step in updates if not step.get("gradient_alignment")])
        diagnostic = updates[0].get("phases", {}).get("gradient_diagnostics")
        if diagnostic is None or not math.isfinite(diagnostic) or diagnostic <= 0:
            raise ValueError("Diagnostic backward overhead must be timed separately")
        # Charge cold cache construction once, and both original diagnostic
        # updates (steps 1 and 64). Do not multiply first-step setup by 64.
        cost = {"update": duration(updates[0]) + 63 * steady + diagnostic}
        for phase, blocks in (("validation", 32), ("training_probe", 16)):
            timings = row.get(phase)
            cost[phase] = ((duration(timings[0]) + (blocks - 1) * maximum(timings[1:]))
                           * (5 if start == 0 else 4)
                           if timings else previous[phase])
        # Only measured incremental work can replace the historical prefix cost.
        cost.update(prefix=previous["prefix"], checkpoint=previous["checkpoint"])
        prefix = windows[start - 4].get("incremental_prefix") if start else None
        if prefix is not None:
            expected = {"scope": "incremental_prefix", "start": start - 4, "end": start,
                        "blocks_total": 160, "block_length": 3840}
            if any(prefix.get(key) != value for key, value in expected.items()):
                raise ValueError("Incremental prefix workload changed")
            samples = prefix["samples"]
            cost["prefix"] = duration(samples[0]) + 159 * maximum(samples[1:])
        costs[key] = cost
    seconds = qat["setup_seconds"] + historical_qat["other_seconds"]
    seconds += sum(sum(row.values()) for row in costs.values())
    stages["train"] = {"seconds": 1.1 * seconds, "windows": costs,
                        "basis": "all_windows_full_loss_plus_overheads_and_ten_percent"}
    total = sum(row["seconds"] for row in stages.values())
    return {"stages": stages, "estimated_seconds": total,
            "estimated_speedup": BASELINE_SECONDS / total,
            "performance_passed": total <= BASELINE_SECONDS / 3,
            "whole_pipeline_speedup": None}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def promotion_gate(evidence):
    """Recompute the estimate and verify evidence without constructing a run."""
    from twinquant.training.moe.backend import VERSION

    if evidence.get("format") != "moe_equal_budget_acceleration_v1":
        raise ValueError("Missing acceleration evidence contract")
    if not evidence.get("passed") or evidence.get("source_sha256") != source_digest():
        raise ValueError("Passing evidence for exactly the current source is required")
    if evidence.get("execution_version") != VERSION:
        raise ValueError("The candidate was not promoted to the production backend")
    required = ("cpu_dense", "sparse_resume", "two_gpu_fresh", "real_numeric",
                "continuous_eight_updates", "route_codes", "qr_step_100", "frozen_tensors")
    if any(evidence.get("checks", {}).get(key) is not True for key in required):
        raise ValueError("Numeric, single-device resume, fresh dual-device training and regression checks must all pass")
    records = {}
    for name in ("rotation", "qat", "historical_qat", "numeric", "auxiliary"):
        record = evidence["reports"][name]
        if digest(record["path"]) != record["sha256"]:
            raise ValueError("Evidence artifact changed: " + name)
        records[name] = read(record["path"])
    for name in ("rotation", "qat", "numeric", "auxiliary"):
        if records[name].get("source_sha256") != evidence["source_sha256"]:
            raise ValueError("Candidate measurements do not match the sealed source")
    if not records["numeric"].get("passed"):
        raise ValueError("Real numeric comparison failed")
    for name in ("rotation", "qat", "auxiliary"):
        report = records[name]
        if report.get("backend") != "optimized":
            raise ValueError("Final timings must use the actual production backend")
        if len(report.get("devices", [])) != 2 or report["devices"] != device_identity():
            raise ValueError("Device identity or topology changed after measurement")
        spec = read(Path(report["source_run"]) / "pipeline.json")
        if report.get("fingerprint") != spec["fingerprint"] or spec["settings"]["model_family"] != "qwen3_moe":
            raise ValueError("Model/data identity changed")
    if records["auxiliary"]["fingerprint"] != records["rotation"]["fingerprint"]:
        raise ValueError("Rotation boundary measurements use a different model/data identity")
    estimate = full_forecast(records["rotation"], records["qat"], records["historical_qat"],
                             records["auxiliary"])
    if not estimate["performance_passed"]:
        raise ValueError("The conservative full-pipeline forecast is below 3x")
    return estimate
