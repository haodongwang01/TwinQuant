"""Rotation optimizer and RNG resume must match an uninterrupted update."""

import pytest
import torch

from tests.workers.rotation_resume import verify


@pytest.mark.parametrize("family", ["qwen3", "llama", "qwen3_moe"])
def test_cpu_rotation_resume_is_exact(tmp_path, family):
    result = verify(tmp_path, family, torch.device("cpu"))
    assert result["resume_exact"] and result["frozen_tensors_unchanged"]
