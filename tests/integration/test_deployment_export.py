"""Training, resume and standalone integer export share one numerical contract."""

from dataclasses import asdict

import pytest
import torch

from tests.helpers import effective, tokenizer, window_blocks
from twinquant.inference.artifacts import load_inference, save_inference
from twinquant.exporting.convert import materialize_integer
from twinquant.training.modeling.integer import configure_arithmetic
from twinquant.exporting.parity import ExportProbes
from twinquant.training.stages.qat.runner import fit_windows
from twinquant.training.stages.qat import (
    TransformTrainingConfig,
    attach_transforms,
    materialize_transforms,
    transform_state,
)


@pytest.mark.gpu
@pytest.mark.parametrize("family,backend", [("qwen3", "reference"), ("llama", "reference"),
                                           ("qwen3_moe", "reference"), ("qwen3_moe", "optimized")])
@pytest.mark.parametrize("arithmetic", ["qdq", "integer"])
@pytest.mark.parametrize("group_size", [32, 64])
def test_train_resume_fold_export_reload(family, backend, arithmetic, tmp_path, group_size):
    if group_size == 64 and family == "qwen3_moe":
        pytest.skip("GS64 is dense-only")
    from twinquant.training.stages.telemetry import ExecutionOptions

    execution = ExecutionOptions(moe_backend=backend)
    config = TransformTrainingConfig(
        arithmetic=arithmetic,
        window_size=1,
        steps=2,
        interval=1,
        accumulation=1,
        ce_weight=1,
        kl_weight=0,
    )
    identity = {"config": asdict(config), "source": "fresh_tiny_training"}
    train, valid = window_blocks(), window_blocks(length=20)
    model = effective(depth=1, family=family, group_size=group_size).cuda()
    attach_transforms(model)
    result = fit_windows(model, train, valid, None, config, tmp_path / "qat", identity, execution=execution)
    assert result["status"] == "complete"
    expected = transform_state(model)
    restored = effective(depth=1, family=family, group_size=group_size).cuda()
    attach_transforms(restored)
    resumed = fit_windows(
        restored, train, valid, None, config, tmp_path / "qat", identity, execution=execution
    )
    assert resumed["status"] == "complete"
    assert all(
        torch.equal(expected[k], v) for k, v in transform_state(restored).items()
    )

    restored.eval().requires_grad_(False)
    ids = train[0]["input_ids"]
    folding = ExportProbes(ids, [8, 16], tmp_path / "folding.json")
    folding.run(restored, "live")
    materialize_transforms(restored)
    folding.run(restored, "materialized")
    configure_arithmetic(restored, "integer")
    deployment = ExportProbes(ids, [8, 16], tmp_path / "integer.json")
    deployment.run(restored, "live")
    materialize_integer(restored)
    deployment.run(restored, "materialized")
    save_inference(restored, tokenizer(), tmp_path / "final")
    reloaded = load_inference(tmp_path / "final", device="cuda")
    assert all(deployment.run(reloaded, "reloaded").values())
