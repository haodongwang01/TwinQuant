"""Sparse routing, coordinate equivalence, and preparation regression coverage."""

import copy

import pytest
import torch
from tests.helpers import native_moe as native

from twinquant.adapters import resolve_adapter
from twinquant.training.artifacts.prepared import load_prepared, save_prepared
from twinquant.training.stages.gptq.calibrate import initialize_gptq
from twinquant.training.stages.rotation.distributed import configure_trainables
from twinquant.training.modeling import adapt_model, iter_linears, qdq_context
from twinquant.training.stages.gptq.rank_training import RankTrainingConfig
from twinquant.training.stages.rotation.runner import initialize_scales


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("normalize", [False, True])
def test_router_preserves_hf_logits_probabilities_and_dtype(dtype, normalize):
    from twinquant.adapters.moe import Router

    original = native(depth=1).to(dtype).model.layers[0].mlp.gate
    original.norm_topk_prob = normalize
    router = Router(original)
    inputs = torch.randn(3, 9, 128, dtype=dtype)
    with torch.no_grad():
        expected = original(inputs)
        actual = router(inputs)
    for reference, value in zip(expected, actual):
        torch.testing.assert_close(value, reference, rtol=0, atol=0)
    assert actual[1].dtype == dtype


@pytest.mark.parametrize("batch", [1, 2, 3])
def test_identity_moe_preserves_logits_and_rotated_router(batch):
    original = native()
    model = adapt_model(copy.deepcopy(original)).eval()
    adapter = resolve_adapter(model.config)
    assert len(adapter.projections(model.model.layers[0])) == 4 + 3 * 4
    ids = torch.randint(0, 128, (batch, 9))
    with torch.no_grad(), qdq_context(model, identity=True):
        expected = original(ids, use_cache=False).logits
        torch.testing.assert_close(model(ids).logits, expected, atol=2e-5, rtol=2e-4)
        rotation = torch.linalg.qr(torch.randn(128, 128)).Q
        model.R1.weight.copy_(rotation)
        router = model.model.layers[0].mlp.gate
        x = torch.randn(batch, 9, 128)
        expected_router = torch.nn.functional.linear(x, router.weight)
        actual_router = router.logits(x @ rotation)
        torch.testing.assert_close(actual_router, expected_router, atol=2e-6, rtol=2e-4)
        assert torch.equal(actual_router.topk(2).indices, expected_router.topk(2).indices)
        torch.testing.assert_close(model(ids).logits, expected, atol=2e-5, rtol=2e-4)


@pytest.mark.parametrize("device,local_training,backend", [
    ("cpu", True, "reference"), ("cpu", False, "reference"),
    pytest.param("cuda:0", True, "reference", marks=pytest.mark.gpu),
    pytest.param("cuda:0", True, "optimized", marks=pytest.mark.gpu),
])
def test_moe_gptq_handles_unobserved_experts_and_prepared_reload(tmp_path, device, local_training, backend):
    model = adapt_model(native()).eval()
    if backend == "optimized":
        from twinquant.training.moe.backend import install

        install(model)
    for layer in model.model.layers:
        layer.mlp.gate.weight.zero_()
    initialize_scales(model, torch.device("cpu"))
    configure_trainables(model, "frozen")
    blocks = [{"input_ids": list(range(i, i + 8))} for i in range(4)]
    config = RankTrainingConfig(steps=2, q_only_steps=1, batch_tokens=4,
                               train_blocks=3, validation_blocks=1,
                               validation_tokens=4, interval=1, spread_weight=.01)
    result = initialize_gptq(model, blocks, torch.device(device), effective=True,
                             rank_training=config if local_training else None, output_refit=True)
    assert len(result["parts"]) == 2 * (4 + 3 * 4) * 3
    unobserved = [r for r in result["parts"] if r.get("fallback") == "rtn_unobserved_expert"]
    assert len(unobserved) == 2 * 2 * 3 * 3
    assert all(m.weight_coordinates == "effective" for _, m in iter_linears(model))
    assert all(layer.mlp.gate.weight_coordinates == "effective" for layer in model.model.layers)
    rebuilt = [r for r in result["parts"] if r["projection"].startswith("mlp.experts.") and "reconstruction" in r]
    assert len(rebuilt) == 2 * 2 * 2
    for _, module in iter_linears(model):
        assert torch.count_nonzero(module.weight) > 0
    save_prepared(model, tmp_path)
    restored = load_prepared(tmp_path, 8).float().eval()
    configure_trainables(restored, "frozen")
    ids = torch.tensor([blocks[0]["input_ids"]])
    with torch.no_grad(), qdq_context(model), qdq_context(restored):
        torch.testing.assert_close(restored(ids).logits, model(ids).logits, rtol=0, atol=0)


def test_moe_unsupported_sparse_layout_is_explicit():
    config = native(depth=1).config
    config.mlp_only_layers = [0]
    with pytest.raises(ValueError, match="every decoder layer"):
        resolve_adapter(config)


@pytest.mark.gpu
def test_moe_dual_gpu_svd_in_a_cold_process():
    import os
    import subprocess
    import sys

    if torch.cuda.device_count() != 2:
        pytest.skip("requires two visible CUDA devices")
    result = subprocess.run(
        [sys.executable, "-B", "-m", "tests.workers.moe_svd"],
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_qat_diagnostics_allow_only_unrouted_expert_gradients():
    from tests.helpers import effective, window_blocks, WindowTargets
    from twinquant.training.stages.qat.runner import train_step
    from twinquant.training.stages.qat import (
        TransformTrainingConfig, attach_transforms, build_optimizer,
        capture_prefix, configure_window, gradient_alignment,
    )

    model = effective(depth=1, family="qwen3_moe")
    model.model.layers[0].mlp.gate.weight.zero_()
    attach_transforms(model)
    config = TransformTrainingConfig(window_size=1, steps=1, teacher_mode="full")
    params = configure_window(model, "qsd", 0, config)
    optimizer = build_optimizer(params, config)
    blocks = window_blocks(length=8)
    model.train()
    with qdq_context(model):
        prefixes = [capture_prefix(model, block, 0) for block in blocks]
        result = train_step(model, params, optimizer, blocks, prefixes,
                            WindowTargets(blocks), 0, 1, config, diagnostics=True)
    assert all(result["gradient_norms"][kind] > 0 for kind in ("q", "s", "alpha", "d"))
    assert all(result["gradient_alignment"][kind]["ce_norm"] > 0 for kind in ("q", "s", "alpha", "d"))
    assert any(p.grad is None for name, p in params.items() if ".experts." in name and name.endswith(".Q"))

    # Sparse routing must not hide an unrelated disconnected dense parameter.
    dense, unused, expert = [torch.nn.Parameter(torch.ones(1)) for _ in range(3)]
    disconnected = {"layer.A": dense, "other.A": unused, "layer.mlp.experts.0.R.A": expert}
    with pytest.raises(RuntimeError, match="unused|used|Disconnected"):
        gradient_alignment(disconnected, dense.square().sum(), dense.sum())


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_grouped_rotation_optimizer_preserves_independent_updates(device):
    import copy
    from types import SimpleNamespace
    from torch import nn
    from twinquant.training.stages.rotation.distributed import build_optimizers

    torch.manual_seed(75)
    dense = nn.Module()
    dense.config = SimpleNamespace(model_type="qwen3")
    dense.layers = nn.ModuleList()
    for _ in range(8):
        layer = nn.Module()
        layer.R = nn.Module()
        layer.R.Q = nn.Parameter(torch.eye(8))
        layer.R.A = nn.Parameter(torch.zeros(8, 8))
        layer.R.log_alpha = nn.Parameter(torch.zeros(1))
        dense.layers.append(layer)
    dense.to(device)
    sparse = copy.deepcopy(dense)
    sparse.config.model_type = "qwen3_moe"
    rates = {name: (1e-4 if name.endswith(".Q") else 2e-4) for name, _ in dense.named_parameters()}
    old, new = build_optimizers(dense, rates), build_optimizers(sparse, rates)
    assert sum(len(o.param_groups) for o in new) == 2
    for step in range(3):
        for index, (a, b) in enumerate(zip(dense.parameters(), sparse.parameters())):
            a.grad = None if index % 3 == step else torch.randn_like(a)
            b.grad = None if a.grad is None else a.grad.clone()
        for optimizer in (*old, *new):
            optimizer.step()
        for a, b in zip(dense.parameters(), sparse.parameters()):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
