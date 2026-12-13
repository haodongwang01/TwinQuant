"""Workflow boundaries and single-device resume remain explicit."""

from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from twinquant import ExportConfig, TrainConfig
from twinquant.artifacts.io import atomic_json, atomic_save, load
from twinquant.training.artifacts.resume import validate_run_resume, validate_stage_start


@pytest.mark.parametrize("source_gpus,target_gpus", [(["2", "3"], "2"), (["2"], "2,3")])
def test_resume_rejected_before_model_loading_or_output_changes(tmp_path, source_gpus, target_gpus):
    atomic_json(tmp_path / "pipeline.json", {"settings": {"gpus": source_gpus}})
    before = (tmp_path / "pipeline.json").read_bytes()
    with pytest.raises(ValueError, match="Dual-GPU"):
        TrainConfig(output_root=tmp_path, model_path=tmp_path / "missing",
                    resume_run=True, gpus=target_gpus)
    assert (tmp_path / "pipeline.json").read_bytes() == before
    assert set(p.name for p in tmp_path.iterdir()) == {"pipeline.json"}


@pytest.mark.parametrize("stage,artifact", [
    ("data", "prepared/data.pt"), ("svd", "prepared/root.pt"),
    ("rotate", "run_state.json"), ("gptq", "gptq/prepared"), ("train", "qat/training.pt"),
])
def test_private_workers_reject_dual_device_restart(tmp_path, stage, artifact):
    path = tmp_path / artifact
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()
    with pytest.raises(ValueError, match="Dual-GPU"):
        validate_stage_start(tmp_path, {"settings": {"gpus": ["2", "3"]}}, stage)
    validate_stage_start(tmp_path, {"settings": {"gpus": ["2"]}}, stage)
    atomic_json(tmp_path / "pipeline.json", {"settings": {"gpus": ["2", "3"]}})
    with pytest.raises(ValueError, match="Dual-GPU"):
        validate_stage_start(tmp_path, {"settings": {"gpus": ["2"]}}, stage)


def test_dual_qat_snapshot_has_no_resume_state_but_remains_exportable(tmp_path, monkeypatch):
    from tests.helpers import effective
    from twinquant.training.stages.qat import attach_transforms, transform_state
    from twinquant.training.stages.qat.runner import save_training, load_training

    model = effective(1)
    attach_transforms(model)
    state = transform_state(model)
    path = tmp_path / "qat/training.pt"
    monkeypatch.setattr("twinquant.training.artifacts.resume.model_device_count", lambda _: 2)
    save_training(path, model, None, {"run": "tiny"}, {"window": 1, "current": None})
    payload = load(path)
    assert payload["optimizer"] is payload["rng"] is None
    assert payload["training_devices"] == 2
    monkeypatch.setattr("twinquant.training.artifacts.resume.model_device_count", lambda _: 1)
    load_training(path, model, {"run": "tiny"})
    for name, value in transform_state(model).items():
        torch.testing.assert_close(value, state[name], rtol=0, atol=0)
    with pytest.raises(ValueError, match="Dual-GPU"):
        load_training(path, model, {"run": "tiny"}, resume=True)
    payload.pop("training_devices")
    atomic_save(path, payload)
    atomic_json(tmp_path / "pipeline.json", {"settings": {"gpus": ["2", "3"]}})
    with pytest.raises(ValueError, match="Dual-GPU"):
        load_training(path, model, {"run": "tiny"}, resume=True)


def test_distributed_weights_can_load_without_optimizer_or_rng(tmp_path, monkeypatch):
    from tests.helpers import tiny
    from twinquant.training.stages.rotation.checkpoint import save_checkpoint, load_checkpoint

    model = tiny()
    monkeypatch.setattr("twinquant.training.artifacts.resume.model_device_count", lambda _: 2)
    save_checkpoint(tmp_path, model, [torch.optim.Adam(model.parameters())], {"fingerprint": "tiny"})
    metadata = json.loads((tmp_path / "metadata.json").read_text())
    assert metadata["training_devices"] == 2 and not metadata["has_optimizer"]
    assert not list(tmp_path.rglob("rng_*.pt"))
    monkeypatch.setattr("twinquant.training.artifacts.resume.model_device_count", lambda _: 1)
    load_checkpoint(tmp_path, model, fingerprint="tiny")
    with pytest.raises(ValueError, match="Dual-GPU"):
        load_checkpoint(tmp_path, model, fingerprint="tiny", restore_rng=True)


@pytest.mark.parametrize("gpus", [["2"], ["2", "3"]])
def test_training_launcher_stops_before_export_and_evaluation(tmp_path, monkeypatch, gpus):
    from twinquant.training.pipeline import orchestrator

    spec = {"fingerprint": "test", "settings": {"gpus": gpus, "smoke": True}}
    monkeypatch.setattr(orchestrator, "initialize", lambda _: (tmp_path, spec))
    calls = []

    class Worker:
        def __init__(self, command, **kwargs):
            stage = command[command.index("--worker") + 1]
            calls.append(stage)
            artifact = stage + ".done"
            (tmp_path / artifact).write_text("finished")
            atomic_json(tmp_path / "stages" / (stage + ".json"), {"artifacts": [artifact]})

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(orchestrator.subprocess, "Popen", Worker)
    result = orchestrator.run_pipeline(TrainConfig())
    assert calls == ["data", "svd", "rotate", "gptq", "train"]
    assert result.final_result["status"] == "trained"
    assert (tmp_path / "training_result.json").is_file()
    assert not (tmp_path / "final").exists()
    assert not (tmp_path / "final_result.json").exists()


def test_export_rejects_incomplete_training_before_loading_model(tmp_path, monkeypatch):
    from twinquant.exporting import worker
    from twinquant.training.stages.qat.runner import SNAPSHOT_FORMAT

    identity = {"run": "tiny"}
    atomic_save(tmp_path / "qat/training.pt", {
        "format": SNAPSHOT_FORMAT, "identity": identity,
        "progress": {"window": 0, "current": None},
    })
    monkeypatch.setattr(worker, "qat_inputs", lambda *args: ([], [], identity))

    def forbidden(*args, **kwargs):
        raise AssertionError("Incomplete export allocated a model")

    monkeypatch.setattr(worker, "source_model", forbidden)
    with pytest.raises(ValueError, match="incomplete"):
        worker.export_run(tmp_path, {"settings": {"training": {"window_size": 1}}, "layout": {"depth": 2}})
    assert not (tmp_path / "final").exists()


def test_export_cli_resolves_saved_gpus_without_importing_training(tmp_path):
    atomic_json(tmp_path / "pipeline.json", {"settings": {"gpus": ["2", "3"]}})
    code = """
import sys
from twinquant.exporting.cli import export_main
export_main(sys.argv[1:])
assert 'torch' not in sys.modules
assert not any(n.startswith('twinquant.training') for n in sys.modules)
"""
    result = subprocess.run([sys.executable, "-c", code, "--run-root", str(tmp_path),
                             "--print-config"], check=True, text=True, capture_output=True)
    assert json.loads(result.stdout)["gpus"] == "2,3"
    from twinquant.exporting.config import resolve_export

    assert resolve_export(ExportConfig(tmp_path, "3")).gpus == "3"


def test_export_api_launches_only_the_export_worker(tmp_path, monkeypatch):
    from twinquant.exporting import api

    atomic_json(tmp_path / "pipeline.json", {"settings": {"gpus": ["2", "3"]}})
    atomic_save(tmp_path / "qat/training.pt", {})
    calls = []

    class Worker:
        def __init__(self, command, **kwargs):
            calls.append((command, kwargs))
            atomic_json(tmp_path / "final/final_result.json", {"status": "exported"})

        def wait(self):
            return 0

    monkeypatch.setattr(api.subprocess, "Popen", Worker)
    result = api.export_model(ExportConfig(tmp_path))
    assert len(calls) == 1 and calls[0][0][2] == "twinquant.exporting.worker"
    assert calls[0][1]["env"]["CUDA_VISIBLE_DEVICES"] == "2,3"
    assert result.output_root == tmp_path / "final"
    assert not (tmp_path / "training_result.json").exists()


def test_export_shell_preserves_paths_and_forwards_public_options(tmp_path):
    import os
    from twinquant.exporting.cli import export_parser

    capture = tmp_path / "capture"
    capture.write_text("#!" + sys.executable + "\nimport json,sys\nprint(json.dumps(sys.argv[1:]))\n")
    capture.chmod(0o755)
    env = {**os.environ, "PYTHON": str(capture), "RUN_ROOT": "/run with spaces/$(literal)",
           "GPUS": "2,3", "PRINT_CONFIG": "true"}
    result = subprocess.run(["bash", "scripts/export.sh"], env=env, check=True,
                            capture_output=True, text=True)
    command = json.loads(result.stdout)
    args = export_parser().parse_args(command[1:])
    assert command[0] == "export.py"
    assert str(args.run_root) == env["RUN_ROOT"]
    assert args.gpus == "2,3" and args.print_config
