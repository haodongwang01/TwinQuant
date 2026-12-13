"""Topology, source and evaluation contracts without allocating large models."""
from pathlib import Path

import pytest

from twinquant.training.stages.qat import parallel as qat_parallel
from twinquant.training.pipeline.config import TrainConfig
from twinquant.exporting.config import ExportConfig, resolve_export


def test_single_replica_noop_and_explicit_four_gpu_initialization():
    assert list(qat_parallel.microbatches(2)) == [0, 1]
    assert qat_parallel.gather([1, 2]) == [1, 2]
    assert qat_parallel.devices(2) == ["cuda:0", "cuda:1"]
    with pytest.raises(ValueError, match="Initialize"):
        qat_parallel.devices(4)


def test_qat_source_is_explicit_and_never_optimizer_resume():
    with pytest.raises(ValueError, match="gptq-source"):
        TrainConfig(phase="qat")
    with pytest.raises(ValueError, match="fresh optimizer"):
        TrainConfig(phase="qat", gptq_source_run=Path("source"), resume_run=True)
    with pytest.raises(ValueError, match="phase qat"):
        TrainConfig(moe_quality="route")


def test_four_gpu_training_exports_on_first_pair_by_default(tmp_path):
    import json
    (tmp_path / "pipeline.json").write_text(json.dumps({"settings": {"gpus": ["0", "1", "2", "3"]}}))
    assert resolve_export(ExportConfig(tmp_path)).gpus == "0,1"
    assert resolve_export(ExportConfig(tmp_path, "2,3")).gpus == "2,3"


def test_four_evaluation_shards_cover_each_sample_exactly_once():
    from tests.helpers import Task
    from twinquant.evaluation.shards import shard_samples
    task = Task()
    indices = [shard_samples(task, "lambada_openai", f"{i}/4")[0]["lambada_openai"] for i in range(4)]
    assert sorted(x for part in indices for x in part) == list(range(len(task.eval_docs)))


def test_paired_accuracy_uses_matched_document_deltas():
    from twinquant.evaluation.comparison import paired_accuracy, METRICS
    before, after = {"samples": {}}, {"samples": {}}
    for task, metric in METRICS.items():
        key = metric.split(",")[0]
        before["samples"][task] = [{"doc_id": i, key: value} for i, value in enumerate([1, 0, 0, 1])]
        after["samples"][task] = [{"doc_id": i, key: value} for i, value in enumerate([0, 1, 1, 1])]
    report = paired_accuracy(after, before)
    for value in report.values():
        assert (value["gained"], value["lost"], value["delta_pp"]) == (2, 1, 25.)
        assert value["paired_95_percent_ci_pp"][0] <= 25 <= value["paired_95_percent_ci_pp"][1]


def test_parallel_evaluation_failure_stops_owned_peers(tmp_path, monkeypatch):
    import subprocess
    import sys
    import time
    from twinquant.evaluation import parallel
    from twinquant.evaluation.config import EvalConfig

    processes = []
    spawn = subprocess.Popen
    def launch(*args, **kwargs):
        command = "import sys; sys.exit(7)" if not processes else "import time; time.sleep(60)"
        process = spawn([sys.executable, "-c", command], stdout=kwargs.get("stdout"),
                        stderr=kwargs.get("stderr"), start_new_session=True)
        processes.append(process)
        return process
    monkeypatch.setattr(parallel.subprocess, "Popen", launch)
    monkeypatch.setattr(parallel, "choose_parallel", lambda config: "data")
    config = EvalConfig(output_path=tmp_path / "failed.json", gpus="0,1,2,3")
    started = time.monotonic()
    try:
        with pytest.raises(RuntimeError, match="workers failed"):
            parallel.evaluate_parallel(config)
        assert all(p.poll() is not None for p in processes)
        assert time.monotonic() - started < 10
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
            process.wait()
