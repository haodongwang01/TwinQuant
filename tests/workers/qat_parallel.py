"""Real tiny MoE two-device versus four-device optimizer equivalence."""
import argparse
from dataclasses import replace
from pathlib import Path
import os

import torch
import torch.distributed as dist

from tests.helpers import effective, window_blocks, WindowTargets
from twinquant.training.stages.qat import parallel
from twinquant.training.stages.runtime import place_model
from twinquant.training.stages.qat import (attach_transforms, configure_window, build_optimizer,
    capture_prefix, TransformTrainingConfig, suffix_logits)
from twinquant.training.stages.qat.runner import train_step, measure, save_training
from twinquant.training.modeling import qdq_context
from twinquant.training.pipeline.recipes import recipe
from twinquant.training.modeling.cache import frozen_training_cache
from twinquant.artifacts.io import atomic_json, load


def relative(a, b):
    return float((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-10))


def run(output, backend, quality="baseline"):
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    parallel.initialize(4)
    rank = parallel.rank()
    devices = parallel.devices(4)
    blocks = window_blocks(8, 32)
    teacher = WindowTargets(blocks)
    config = TransformTrainingConfig(window_size=2, steps=2, accumulation=2,
                                    ce_weight=1, kl_weight=.1, temperature=1, teacher_mode="full")
    config = recipe(config, quality)

    def setup():
        model = effective(depth=2, family="qwen3_moe")
        place_model(model, devices)
        attach_transforms(model)
        if backend == "optimized":
            from twinquant.training.moe.backend import install
            install(model)
        params = configure_window(model, "qsd", 0, config)
        return model.train(), params, build_optimizer(params, config)

    reference, rp, ro = setup()
    candidate, cp, co = setup()
    with qdq_context(reference), qdq_context(candidate), frozen_training_cache(reference), frozen_training_cache(candidate):
        rprefix = [capture_prefix(reference, b, 0) for b in blocks]
        cprefix = [capture_prefix(candidate, b, 0) for b in blocks]
        torch.testing.assert_close(suffix_logits(candidate, cprefix[0], 0), suffix_logits(reference, rprefix[0], 0), rtol=0, atol=0)
        records = []
        for step in (1, 2):
            parallel._ACTIVE = False
            expected = train_step(reference, rp, ro, blocks, rprefix, teacher, 0, step, config, moe_backend=backend)
            parallel._ACTIVE = True
            actual = train_step(candidate, cp, co, blocks, cprefix, teacher, 0, step, config, moe_backend=backend)
            errors = []
            for name in rp:
                a, b = cp[name], rp[name]
                assert (a.grad is None) == (b.grad is None), name
                if a.grad is not None:
                    error = relative(a.grad, b.grad)
                    assert error <= 1e-4, (name, "gradient", error)
                    errors.append(error)
                error = relative(a, b)
                assert error <= 1e-5, (name, "update", error)
            assert abs(actual["ce"] - expected["ce"]) < 1e-7
            records.append({"step": step, "maximum_gradient_relative": max(errors),
                            "maximum_update_relative": max(relative(cp[n], rp[n]) for n in rp)})
        parallel._ACTIVE = False
        expected = measure(reference, blocks, lambda: False, prefixes=rprefix, teacher=teacher, config=config)
        parallel._ACTIVE = True
        actual = measure(candidate, blocks, lambda: False, prefixes=cprefix, teacher=teacher, config=config)
        assert abs(actual["mean_nll"] - expected["mean_nll"]) < 1e-7
        assert actual["block_tokens"] == expected["block_tokens"]
    # Unequal sparse activity: one expert per replica, plus a globally absent one.
    sparse = {str(i): torch.nn.Parameter(torch.ones(7, device=devices[i % 2])) for i in range(3)}
    sparse[str(rank)].grad = torch.full_like(sparse[str(rank)], rank + 1.)
    parallel.synchronize_gradients(sparse, bucket_elements=8)
    assert torch.equal(sparse["0"].grad, torch.ones_like(sparse["0"]))
    assert torch.equal(sparse["1"].grad, torch.full_like(sparse["1"], 2.))
    assert sparse["2"].grad is None
    save_training(output / "training.pt", candidate, co, {}, {})
    dist.barrier()
    payload = load(output / "training.pt")
    assert payload["training_devices"] == 4 and payload["optimizer"] is None and payload["rng"] is None
    atomic_json(output / f"rank{rank}.json", {"passed": True, "backend": backend, "quality": quality, "steps": records,
                                             "validation_blocks": actual["validation_blocks"], "sparse_activity": True})
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backend", choices=("reference", "optimized"), default="optimized")
    parser.add_argument("--quality", choices=("baseline", "margin_t1_nll", "margin_t1_low_kd_nll", "kd_t1_nll"), default="baseline")
    args = parser.parse_args()
    run(args.output, args.backend, args.quality)
