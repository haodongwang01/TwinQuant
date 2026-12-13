"""Single-device training resume policy, shared by all training entrypoints."""

import json
import os
from pathlib import Path


def require_single_device(*counts):
    if any(count > 1 for count in counts):
        raise ValueError(
            "Dual-GPU training resume is not supported; start a fresh run "
            "or export the completed training weights"
        )


def run_device_count(root):
    path = Path(root) / "pipeline.json"
    if not path.is_file():
        return 1
    return len(json.loads(path.read_text())["settings"]["gpus"])


def validate_run_resume(root, gpus):
    require_single_device(
        len(gpus.split(",")) if gpus else 1,
        run_device_count(root),
        int(os.environ.get("WORLD_SIZE", "1")),
    )


def model_device_count(model):
    import torch.distributed as dist

    distributed = dist.get_world_size() if dist.is_initialized() else int(os.environ.get("WORLD_SIZE", "1"))
    devices = {p.device for p in model.parameters() if p.device.type == "cuda"}
    return max(1, distributed, len(devices))


def validate_stage_start(root, spec, stage):
    """Direct worker calls may not bypass the dual-device fresh-run rule."""
    if max(len(spec["settings"]["gpus"]), run_device_count(root)) == 1:
        return
    outputs = {
        "data": ("prepared/data.pt", "data/teacher"),
        "svd": ("prepared/root.pt",),
        "rotate": ("latest.json", "run_state.json", "checkpoints/rotate"),
        "gptq": ("gptq/prepared",),
        "train": ("qat/training.pt", "qat/progress.json"),
    }
    if any((root / name).exists() for name in (*outputs[stage], f"stages/{stage}.json")):
        require_single_device(2)
