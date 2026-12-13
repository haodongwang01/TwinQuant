"""Transient telemetry I/O must not stop expensive model workers."""
import errno
import json
from pathlib import Path

import pytest

from twinquant.artifacts.io import read_json, read_progress


def test_stale_json_handle_is_reopened(monkeypatch, tmp_path):
    path = tmp_path / "status.json"
    path.write_text('{"step": 32}')
    original = Path.read_text
    attempts = []
    def read(self, *args, **kwargs):
        attempts.append(self)
        if len(attempts) <= 2:
            raise OSError(errno.ESTALE, "Stale file handle")
        return original(self, *args, **kwargs)
    monkeypatch.setattr(Path, "read_text", read)
    monkeypatch.setattr("twinquant.artifacts.io.time.sleep", lambda _: None)
    assert read_json(path) == {"step": 32}
    assert len(attempts) == 3


def test_critical_artifacts_still_reject_corruption_but_progress_is_optional(tmp_path):
    path = tmp_path / "status.json"
    path.write_text("{")
    with pytest.raises(json.JSONDecodeError):
        read_json(path)
    assert "telemetry_warning" in read_progress(path)
    path.unlink()
    assert "telemetry_warning" in read_progress(path)


def test_progress_exhausted_retries_are_nonfatal(monkeypatch):
    def stale(*args, **kwargs):
        raise OSError(errno.ESTALE, "Stale file handle")
    monkeypatch.setattr(Path, "read_text", stale)
    monkeypatch.setattr("twinquant.artifacts.io.time.sleep", lambda _: None)
    with pytest.raises(OSError):
        read_json("model-manifest.json")
    assert "Stale file handle" in read_progress("progress.json")["telemetry_warning"]


def test_training_launcher_survives_unreadable_progress(monkeypatch, tmp_path):
    import subprocess
    from twinquant.training.pipeline import orchestrator
    class Worker:
        def __init__(self):
            self.calls = 0
        def wait(self, timeout):
            self.calls += 1
            if self.calls == 1:
                raise subprocess.TimeoutExpired("worker", timeout)
            return 0
    monkeypatch.setattr(orchestrator, "read_progress", lambda _: {"telemetry_warning": "stale"})
    worker = Worker()
    assert orchestrator.wait_worker(worker, tmp_path, "train", 0) == 0
    assert worker.calls == 2

