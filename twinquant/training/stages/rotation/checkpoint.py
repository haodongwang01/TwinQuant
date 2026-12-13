"""Atomic distributed delta checkpoints and optimizer resume state."""

from __future__ import annotations
from twinquant.training.stages.rotation.distributed import rotation_name, rank, world_size, barrier
import json
import random
import uuid
from pathlib import Path
import torch
import torch.distributed as dist
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_model_state_dict,
    set_model_state_dict,
    get_optimizer_state_dict,
    set_optimizer_state_dict,
)
from twinquant.training.modeling.linear import iter_linears
from twinquant.artifacts.io import atomic_json, atomic_save, load


def mutable_names(model, trained_layers=()):
    prefixes = tuple(f"model.layers.{i}." for i in trained_layers)
    parameters = [
        name
        for name, _ in model.named_parameters()
        if rotation_name(name)
        or name.endswith((".log_scale", ".log_delta"))
        or (
            prefixes
            and name.startswith(prefixes)
            and name.rsplit(".", 1)[-1] in ("weight", "L1", "L2")
        )
    ]
    return parameters + [
        name for name, _ in model.named_buffers() if name.endswith(".initial_scale")
    ]


def save_checkpoint(path, model, optimizers, metadata):
    """Prepared FP32 weights are immutable; save only mutable state and deltas."""
    if any(getattr(m, "_qat_transform", None) is not None for _, m in iter_linears(model)):
        raise ValueError("Live QAT transforms require their source-relative training snapshot")
    import torch.distributed.checkpoint as dcp

    from twinquant.training.artifacts.resume import model_device_count

    training_devices = model_device_count(model)
    optimizers = optimizers if training_devices == 1 else ()
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    names = mutable_names(model, metadata.get("trained_layers", []))
    if (
        model.config.model_type == "qwen3_moe"
        and metadata.get("stage_name") in ("rotate", "rotated", "rotation_identity")
        and not metadata.get("trained_layers")
    ):
        # The rotation stage never updates scale masters or input smoothing.
        # They already live in this run's immutable prepared source. Saving
        # them once per expert would replicate several GB in every snapshot.
        names = [name for name in names if rotation_name(name)]
    state = get_model_state_dict(model)
    state = {name: state[name] for name in names}
    payload = {"model": state}
    if optimizers:
        payload["optimizer"] = get_optimizer_state_dict(model, optimizers)
    # Commit a new storage generation, then atomically switch metadata.
    # An interrupted rewrite leaves the previous generation resumable.
    generations = ["state_" + uuid.uuid4().hex if rank() == 0 else None]
    if world_size() > 1:
        dist.broadcast_object_list(generations, src=0)
    storage = path / generations[0]
    dcp.save(payload, checkpoint_id=storage)
    if optimizers:
        atomic_save(
            storage / f"rng_{rank()}.pt",
            {
                "torch": torch.get_rng_state(),
                "python": random.getstate(),
                "cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
            },
        )
    barrier()
    if rank() == 0:
        atomic_json(
            path / "metadata.json",
            {
                **metadata,
                "names": names,
                "world_size": world_size(),
                "training_devices": training_devices,
                "has_optimizer": bool(optimizers),
                "storage_directory": generations[0],
            },
        )
    barrier()


def load_checkpoint(path, model, *, fingerprint, optimizers=(), restore_rng=False):
    import torch.distributed.checkpoint as dcp

    path = Path(path)
    meta = json.loads((path / "metadata.json").read_text())
    if meta["fingerprint"] != fingerprint:
        raise ValueError("Checkpoint model/data/quantization fingerprint mismatch")
    if optimizers or restore_rng:
        from twinquant.training.artifacts.resume import model_device_count, require_single_device

        require_single_device(
            model_device_count(model), meta.get("training_devices", meta["world_size"])
        )
        if not meta["has_optimizer"]:
            raise ValueError("Model-only checkpoints cannot restore training state")
    state = get_model_state_dict(model)
    payload = {"model": {name: state[name] for name in meta["names"]}}
    if optimizers and meta["has_optimizer"]:
        payload["optimizer"] = get_optimizer_state_dict(model, optimizers)
    storage = path / meta.get("storage_directory", "state")
    sparse_optimizer = "optimizer" in payload and model.config.model_type == "qwen3_moe"
    if sparse_optimizer:
        # DCP initializes a new optimizer's state for every parameter. Sparse
        # experts that have never received a gradient intentionally have no
        # saved state. Remove only wholly absent states from the load template;
        # missing fields of an existing state must still fail strict loading.
        saved = dcp.FileSystemReader(storage).read_metadata()
        present = {path[2] for path in saved.planner_data.values()
                   if len(path) >= 3 and path[:2] == ("optimizer", "state")}
        template = payload["optimizer"]["state"]
        for name in list(template):
            if name not in present:
                del template[name]
    dcp.load(payload, checkpoint_id=storage)
    set_model_state_dict(model, payload["model"], options=StateDictOptions(strict=False))
    from twinquant.training.modeling.cache import clear_training_caches

    clear_training_caches(model)
    if "optimizer" in payload:
        # File loading above is strict for every stored field. This option only
        # lets the optimizer splitter retain intentionally absent sparse states.
        set_optimizer_state_dict(model, optimizers, payload["optimizer"],
                                 options=StateDictOptions(strict=not sparse_optimizer))
    if restore_rng:
        rng_root = storage if "storage_directory" in meta else path
        rng = load(rng_root / f"rng_{rank()}.pt")
        torch.set_rng_state(rng["torch"])
        random.setstate(rng["python"])
        if rng["cuda"] is not None:
            torch.cuda.set_rng_state(rng["cuda"])
    return meta
