"""Atomic metadata and current training tensor I/O."""

from __future__ import annotations
import json
import errno
import time
from pathlib import Path
import torch


def read_json(path, *, attempts=5):
    """Reopen stale network-filesystem handles; keep malformed artifacts fatal."""
    path = Path(path)
    for attempt in range(attempts):
        try:
            return json.loads(path.read_text())
        except OSError as error:
            if error.errno != errno.ESTALE or attempt + 1 == attempts:
                raise
            time.sleep(0.05 * 2**attempt)


def read_progress(path):
    """Telemetry is optional and must never terminate a healthy worker."""
    try:
        return read_json(path)
    except (OSError, json.JSONDecodeError) as error:
        return {"telemetry_warning": str(error)}


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def atomic_save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def load(path, *, mmap=False):
    return torch.load(path, map_location="cpu", weights_only=False, mmap=mmap)
