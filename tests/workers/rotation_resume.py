"""Verify exact single-device rotation resume."""

import argparse
from contextlib import contextmanager
from dataclasses import replace
import os
from pathlib import Path
import random
import shutil

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
import torch.distributed as dist
from transformers import (Qwen3Config, Qwen3ForCausalLM, LlamaConfig, LlamaForCausalLM,
                          Qwen3MoeConfig, Qwen3MoeForCausalLM)

from twinquant.adapters import get_adapter
from twinquant.training.stages.rotation.checkpoint import load_checkpoint
from twinquant.artifacts.io import atomic_json, atomic_save
from twinquant.training.artifacts.prepared import save_prepared, load_prepared
from twinquant.training.pipeline.config import TrainConfig
from twinquant.data.recipe import DataRecipe
from twinquant.data.splits import BlockSplit, DataSplits
from twinquant.training.stages.data import prepare_teacher
from twinquant.training.stages.rotation.distributed import initialize_distributed, rank, world_size, barrier
from twinquant.training.modeling import iter_linears, adapt_model
from twinquant.training.pipeline.options import PipelineOptions
from twinquant.training.stages.rotation.runner import RotationRunner, clear_memory


def seed():
    torch.manual_seed(71)
    random.seed(71)


def prepare(root, family):
    seed()
    config_class, model_class = (
        (Qwen3Config, Qwen3ForCausalLM) if family == "qwen3" else (LlamaConfig, LlamaForCausalLM)
    )
    extras = {}
    if family == "qwen3_moe":
        config_class, model_class = Qwen3MoeConfig, Qwen3MoeForCausalLM
        extras = dict(moe_intermediate_size=64, num_experts=4, num_experts_per_tok=2)
    config = config_class(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        **extras,
    )
    config._attn_implementation = "sdpa"
    teacher = model_class(config).bfloat16().eval()
    adapter = get_adapter(family)
    adapter.restore_buffers(teacher)
    rows = tuple({"input_ids": [(i * 7 + j) % 128 for j in range(16)]} for i in range(6))
    train = BlockSplit(
        rows, tuple(f"train:{i}" for i in range(6)), ("wikitext",) * 4 + ("longalign",) * 2
    )
    empty = BlockSplit((), (), ())
    data = {"splits": DataSplits(train, empty, empty, empty), "choices": {}}
    atomic_save(root / "source/data.pt", data)
    prepare_teacher(
        teacher, data, root / "source/teacher", torch.device("cpu"), indices=(0, 1, 2, 4), length=16
    )
    model = adapt_model(teacher)
    for _, projection in iter_linears(model):
        projection.initialize_scales()
    save_prepared(model, root / "source")
    for name in ("reference", "interrupted"):
        target = root / name / "prepared"
        target.parent.mkdir(parents=True)
        shutil.copytree(root / "source", target)


def state_at(root, fingerprint):
    model = load_prepared(root / "prepared", 8)
    load_checkpoint(root / "checkpoints/rotated", model, fingerprint=fingerprint)
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def verify(root, family, device, moe_backend="reference"):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    from twinquant.training.artifacts.resume import require_single_device

    require_single_device(world_size())
    if rank() == 0:
        prepare(root, family)
    barrier()
    options = replace(
        PipelineOptions.preset("smoke"),
        rotation_steps=2,
        rotation_length=16,
        rotation_checkpoint_every=1,
    )
    recipe = DataRecipe(wiki_train_blocks=4, longalign_train_blocks=2, block_size=16)
    fingerprint = "rotation-resume-" + family
    config = TrainConfig(output_root=root / "reference", pipeline_options=options,
                         model_family=family, moe_backend=moe_backend)
    seed()
    reference = RotationRunner(config, recipe, 1, device, fingerprint)
    reference.rotate()
    del reference
    clear_memory()
    expected = state_at(config.output_root, fingerprint)

    seed()
    config = replace(config, output_root=root / "interrupted")
    interrupted = RotationRunner(config, recipe, 1, device, fingerprint)
    calls = 0

    def stop_after_update():
        nonlocal calls
        calls += 1
        return calls > 1

    try:
        interrupted.rotate(stop_requested=stop_after_update)
    except InterruptedError:
        pass
    else:
        raise AssertionError("The rotation worker did not stop after its first update")
    del interrupted
    clear_memory()
    import json

    checkpoint = Path(json.loads((config.output_root / "latest.json").read_text())["checkpoint"])
    resumed = RotationRunner(
        replace(config, rotation_checkpoint=checkpoint), recipe, 1, device, fingerprint
    )
    resumed.rotate()
    del resumed
    clear_memory()
    actual = state_at(config.output_root, fingerprint)
    assert set(actual) == set(expected)
    for name in expected:
        torch.testing.assert_close(actual[name], expected[name], rtol=0, atol=0, msg=name)
    initial = load_prepared(root / "source", 8).state_dict()
    moved = [name for name in initial if not torch.equal(initial[name], expected[name])]
    assert moved and all(
        name.startswith("R1.") or ".R." in name or ".R2." in name for name in moved
    )
    result = {
        "passed": True,
        "family": family,
        "world_size": world_size(),
        "resume_exact": True,
        "frozen_tensors_unchanged": True,
        "updated_parameters": moved,
    }
    if rank() == 0:
        atomic_json(root / "result.json", result)
    barrier()
    return result


@contextmanager
def candidate_execution(candidate):
    """Exercise the real runner without promoting an experimental backend."""
    if candidate is None:
        yield
        return
    from unittest.mock import patch
    from tests.workers.moe_step_profile import install_candidate
    from twinquant.training.stages.rotation import runner as rotation
    from twinquant.training.moe.rotation import install_batched_rotation

    load_model, build = rotation.load_prepared, rotation.build_optimizers

    def prepared(*args, **kwargs):
        model = load_model(*args, **kwargs)
        install_candidate(model, candidate)
        return model

    def optimizers(*args, **kwargs):
        result = build(*args, **kwargs)
        install_batched_rotation(result, graphs=True)
        return result

    with (patch.object(rotation, "load_prepared", prepared),
          patch.object(rotation, "build_optimizers", optimizers)):
        yield


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--family", choices=("qwen3", "llama", "qwen3_moe"), required=True)
    parser.add_argument("--moe-backend", choices=("reference", "optimized"), default="reference")
    parser.add_argument("--candidate", choices=("activation_rotation",),
                        help="Isolated diagnostic; does not change the production backend")
    args = parser.parse_args()
    if args.candidate and (args.family != "qwen3_moe" or args.moe_backend != "optimized"):
        parser.error("The execution candidate requires the optimized MoE runner")
    from twinquant.training.artifacts.resume import require_single_device

    require_single_device(int(os.environ.get("WORLD_SIZE", "1")))
    device = initialize_distributed()
    with candidate_execution(args.candidate):
        result = verify(args.output_root, args.family, device, args.moe_backend)
    if rank() == 0:
        from tests.workers.common import source_digest

        result.update(source_sha256=source_digest(), moe_backend=args.moe_backend,
                      execution_candidate=args.candidate)
        atomic_json(args.output_root / "result.json", result)
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
