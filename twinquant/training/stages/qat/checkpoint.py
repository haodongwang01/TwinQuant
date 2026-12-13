"""QAT snapshot persistence, RNG capture, and frozen-weight integrity hashing."""

from __future__ import annotations

import hashlib
from pathlib import Path
import random

import torch

from twinquant.artifacts.io import atomic_save, load
from twinquant.training.modeling.linear import iter_linears
import twinquant.training.stages.qat.parallel as qat_parallel
from twinquant.training.stages.qat.transforms import (
    restore_transforms,
    transform_parameters,
    transform_state,
)

SNAPSHOT_FORMAT = "qwen_effective_transform_training_v1"


def tensor_hash(tensor):
    return hashlib.sha256(
        tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    ).hexdigest()


def frozen_tensor_hashes(model):
    transforms = set(transform_parameters(model))
    return {
        name: tensor_hash(value)
        for name, value in model.state_dict().items()
        if name not in transforms
    }


def transform_movement(model, baseline):
    current = transform_state(model)
    return {
        kind: max(
            (
                float((value - baseline[name]).norm())
                for name, value in current.items()
                if name.endswith(suffix)
            ),
            default=0.0,
        )
        for kind, suffix in (
            ("q", ".Q"),
            ("s", ".A"),
            ("alpha", ".log_alpha"),
            ("d", ".log_delta"),
            ("scale", ".log_scale"),
            ("l1", ".L1"),
            ("l2", ".L2"),
        )
    }


def rng_state():
    return {
        "torch": torch.get_rng_state(),
        "python": random.getstate(),
        "cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
        "cuda_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def restore_rng(state):
    torch.set_rng_state(state["torch"])
    random.setstate(state["python"])
    if state.get("cuda_all") is not None:
        torch.cuda.set_rng_state_all(state["cuda_all"])
    elif state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"])


def save_training(path, model, optimizer, identity, state):
    from twinquant.training.artifacts.resume import model_device_count

    if not qat_parallel.writer():
        return
    training_devices = qat_parallel.physical_devices(model)
    resumable = training_devices == 1
    atomic_save(
        path,
        {
            "format": SNAPSHOT_FORMAT,
            "identity": identity,
            "transforms": transform_state(model),
            "optimizer": optimizer.state_dict() if optimizer and resumable else None,
            "rng": rng_state() if resumable else None,
            "training_devices": training_devices,
            "progress": state,
        },
    )


def load_training(path, model, identity, *, resume=False, payload=None):
    payload = load(path) if payload is None else payload
    if resume:
        from twinquant.training.artifacts.resume import model_device_count, require_single_device, run_device_count

        require_single_device(model_device_count(model), payload.get("training_devices", 1),
                              run_device_count(Path(path).parent.parent))
    if payload["format"] != SNAPSHOT_FORMAT or payload["identity"] != identity:
        raise ValueError("Source-relative QAT snapshot identity mismatch")
    if any(
        getattr(m, "_qat_transform", None) is None
        for _, m in iter_linears(model)
        if m.packed_weight_bits == 4
    ):
        raise ValueError("Capture source transforms before restoring QAT state")
    restore_transforms(model, payload["transforms"])
    return payload

