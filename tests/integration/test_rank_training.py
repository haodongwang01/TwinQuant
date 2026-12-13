from tests.helpers import tiny
import pytest
import torch
from twinquant.training.modeling import qdq_context
from twinquant.training.stages.gptq.calibrate import initialize_gptq
from twinquant.training.stages.gptq.rank_training import (
    RankTrainingConfig,
    cayley_step,
    native_reference,
    qdq_ste,
    train_projection,
)
from twinquant.training.quantization.reference import symmetric_quant_qdq
from twinquant.training.stages.gptq.reconstruction import OutputReconstruction, ProjectionReference
from twinquant.training.artifacts.prepared import save_prepared, load_prepared
from twinquant.training.stages.rotation.distributed import configure_trainables


def small_config(**kw):
    return RankTrainingConfig(
        steps=8,
        q_only_steps=4,
        batch_tokens=16,
        train_blocks=2,
        validation_blocks=1,
        validation_tokens=8,
        interval=2,
        **kw,
    )


def test_cayley_is_descent_with_controlled_nonzero_step():
    torch.manual_seed(1)
    q = torch.eye(64)
    gradient = torch.randn_like(q)
    before = (q * gradient).sum()
    stats = cayley_step(q, gradient, 0.02)
    assert (q * gradient).sum() < before
    assert 0.019 < stats["q_relative_step"] < 0.021
    torch.testing.assert_close(q.T @ q, torch.eye(64), rtol=1e-5, atol=1e-6)
    saved = q.clone()
    cayley_step(q, torch.zeros_like(q), 0.02)
    assert torch.equal(saved, q)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_local_ste_has_exact_quantized_forward_and_identity_backward(dtype):
    x = (torch.randn(3, 64) * 7).to(dtype).requires_grad_()
    actual = qdq_ste(x)
    assert torch.equal(actual, symmetric_quant_qdq(x, bits=4, group_size=32))
    actual.float().sum().backward()
    assert torch.equal(x.grad, torch.ones_like(x))


@pytest.mark.parametrize("spread", [0.0, 0.01])
def test_local_training_whitelist_best_state_and_diagnostics(spread):
    model = tiny().eval()
    module = model.model.layers[0].mlp.gate_proj
    blocks = [torch.randn(16, 64).bfloat16() for _ in range(3)]
    reference = native_reference(module)
    residual = symmetric_quant_qdq(reference.e, bits=4, group_size=32)
    before = {name: p.clone() for name, p in model.state_dict().items() if ".R." not in name}
    with torch.no_grad():
        report = train_projection(
            module, blocks, reference, residual, small_config(spread_weight=spread), name="gate"
        )
    assert report["best"]["output_nmse"] <= report["baseline"]["output_nmse"]
    assert report["gradient_components"]["spread"]["tangent_norm"] > 0
    assert report["history"][-1]["transform"]["q_relative_identity"] > 0.005
    assert report["transform"]["q_orthogonality_error"] < 1e-5
    assert not any(p.requires_grad for p in model.parameters())
    assert all(torch.equal(model.state_dict()[name], value) for name, value in before.items())
    assert all(p.grad is None for p in module.R.parameters())


def test_interruption_freezes_and_restores_a_valid_state():
    model = tiny().eval()
    module = model.model.layers[0].self_attn.q_proj
    reference = native_reference(module)
    calls = [0]

    def stop():
        calls[0] += 1
        return calls[0] > 3

    with pytest.raises(InterruptedError):
        train_projection(
            module,
            [torch.randn(16, 64).bfloat16() for _ in range(3)],
            reference,
            symmetric_quant_qdq(reference.e, bits=4, group_size=32),
            small_config(),
            name="q",
            stop_requested=stop,
        )
    assert not any(p.requires_grad for p in model.parameters())
    torch.testing.assert_close(module.R.Q.T @ module.R.Q, torch.eye(64), rtol=1e-5, atol=1e-6)


def test_sparse_empty_blocks_preserve_split_and_training_result():
    import copy
    from dataclasses import replace

    model = tiny().eval()
    module = model.model.layers[0].mlp.gate_proj
    condensed_module = copy.deepcopy(module)
    train, valid = torch.randn(16, 64).bfloat16(), torch.randn(8, 64).bfloat16()
    empty = torch.empty(0, 64, dtype=train.dtype)
    config = replace(small_config(), validation_blocks=2)
    reference = native_reference(module)
    residual = symmetric_quant_qdq(reference.e, bits=4, group_size=32)
    a = train_projection(module, [empty, train, valid, empty], reference, residual, config, name="sparse")
    b = train_projection(condensed_module, [train, valid], reference, residual,
                         replace(config, train_blocks=1, validation_blocks=1), name="sparse")
    assert a["best"] == b["best"]
    for name, value in module.R.state_dict().items():
        torch.testing.assert_close(value, condensed_module.R.state_dict()[name], rtol=0, atol=0)


def test_ridge_prior_can_follow_new_coordinates_without_changing_reference():
    a, b, e = torch.randn(12, 64), torch.randn(64, 32), torch.randn(12, 32)
    reference = ProjectionReference(a, b, e)
    prior = -a.clone()
    fit = OutputReconstruction(reference, prior_a=prior)
    fit.add_batch(torch.zeros(8, 64), torch.zeros(8, 12), torch.ones(8, 12))
    fitted, _ = fit.solve()
    assert torch.equal(fitted, prior)
    assert torch.equal(reference.a, a)


def test_rank_training_gptq_and_checkpoint_roundtrip(tmp_path):
    model = tiny().eval()
    blocks = [{"input_ids": list(range(start, start + 16))} for start in (8, 24, 40)]
    report = initialize_gptq(
        model,
        blocks,
        "cpu",
        effective=True,
        output_refit=True,
        rank_training=small_config(),
        block_size=16,
    )
    assert len(report["parts"]) == 21
    learned = [p["rank_training"] for p in report["parts"] if "rank_training" in p]
    assert len(learned) == 6
    assert all(p["bits"] == 8 for p in report["parts"] if p["projection"] == "mlp.down_proj")
    assert len(report["folding_checks"]) == 7
    assert max(c["fp32_relative_error"] for c in report["folding_checks"]) < 1e-5
    save_prepared(model, tmp_path)
    restored = load_prepared(tmp_path, 8).eval()
    configure_trainables(restored, "frozen")
    ids = torch.tensor([blocks[0]["input_ids"]])
    with torch.no_grad(), qdq_context(model), qdq_context(restored):
        torch.testing.assert_close(model(ids).logits, restored(ids).logits, rtol=0, atol=0)
