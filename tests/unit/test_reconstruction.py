from tests.helpers import tiny, transforms
import pytest
import torch
from twinquant.training.modeling import iter_linears, qdq_context
from twinquant.training.stages.rotation.distributed import configure_trainables
from twinquant.training.stages.gptq.calibrate import initialize_gptq
from twinquant.training.stages.gptq.reconstruction import (
    ProjectionReference,
    OutputReconstruction,
    fold_layer,
    signed_hadamard,
)
from twinquant.training.artifacts.prepared import save_prepared, load_prepared


@pytest.mark.parametrize("mix", [False, True])
def test_fold_all_roles_and_checkpoint_roundtrip(tmp_path, mix):
    model = tiny()
    transforms(model)
    original_refs = {}
    with torch.no_grad():
        for name, module in iter_linears(model.model.layers[0]):
            scale = module._smooth_ref()() if module._smooth_ref else None
            a, b = module.factors(scale)
            e = torch.cat(
                [
                    module.residual_rows(i, min(i + 256, module.out_features), scale)
                    for i in range(0, module.out_features, 256)
                ]
            )
            original_refs[name] = a @ b + e
        refs, checks = fold_layer(model.model.layers[0], 0, mix=mix, references=True)
        assert len(checks) == 7 and len(refs) == 6
        for name, module in iter_linears(model.model.layers[0]):
            scale = module._smooth_ref()() if module._smooth_ref else None
            a, b = module.factors(scale)
            actual = a @ b + module.residual_rows(0, module.out_features, scale)
            torch.testing.assert_close(actual, original_refs[name], rtol=1e-4, atol=1e-6)
        saved_reference = refs["self_attn.q_proj"].a.clone()
        model.model.layers[0].self_attn.q_proj.L1.add_(0.1)
        assert torch.equal(refs["self_attn.q_proj"].a, saved_reference)
    model.config.weight_coordinates = "effective"
    with pytest.raises(ValueError, match="frozen"):
        configure_trainables(model, "global")
    with pytest.raises(ValueError, match="already"):
        fold_layer(model.model.layers[0], 0)
    save_prepared(model, tmp_path)
    restored = load_prepared(tmp_path, 8).eval()
    configure_trainables(restored, "frozen")
    ids = torch.arange(10, 26)[None]
    with torch.no_grad(), qdq_context(model), qdq_context(restored):
        torch.testing.assert_close(model(ids).logits, restored(ids).logits, rtol=0, atol=0)


def test_identity_effective_gptq_is_exact_native_gptq(tmp_path):
    native = tiny()
    save_prepared(native, tmp_path)
    effective = load_prepared(tmp_path, 8).eval()
    configure_trainables(effective, "frozen")
    blocks = [{"input_ids": list(range(8, 40))}]
    initialize_gptq(native, blocks, "cpu", block_size=16)
    initialize_gptq(effective, blocks, "cpu", effective=True, block_size=16)
    for (name, m), (_, n) in zip(iter_linears(native), iter_linears(effective)):
        for part, weight, other in [
            ("l1r", m.L1, n.L1),
            ("rtl2", m.L2, n.L2),
            ("e", m.weight, n.weight),
        ]:
            torch.testing.assert_close(
                m.quantize(weight, part), n.quantize(other, part), rtol=0, atol=0
            )
    ids = torch.tensor([blocks[0]["input_ids"]])
    with torch.no_grad(), qdq_context(native), qdq_context(effective):
        torch.testing.assert_close(native(ids).logits, effective(ids).logits, rtol=0, atol=0)


def test_streaming_ridge_matches_direct_solution_and_handles_zero_energy():
    torch.manual_seed(4)
    a0, target_a = torch.randn(12, 8), torch.randn(12, 8)
    ref = ProjectionReference(a0, torch.empty(0), torch.empty(0))
    fit = OutputReconstruction(ref)
    z = torch.randn(64, 8)
    z[:, -1] = z[:, 0]  # rank deficient; ridge has a unique finite solution.
    y = z @ target_a.T
    fit.add_batch(z[:20], y[:20], y[:20])
    fit.add_batch(z[20:], y[20:], y[20:])
    actual, metrics = fit.solve()
    ridge = metrics["lambda"]
    expected = torch.linalg.solve(
        z.double().T @ z.double() / len(z) + ridge * torch.eye(8),
        z.double().T @ y.double() / len(z) + ridge * a0.double().T,
    ).T.float()
    torch.testing.assert_close(actual, expected, rtol=3e-5, atol=3e-5)
    assert metrics["fp32_accumulation_nmse_fitted"] < metrics["fp32_accumulation_nmse_before"]
    empty = OutputReconstruction(ref)
    with pytest.raises(ValueError, match="requires"):
        empty.solve()
    empty.add_batch(torch.zeros_like(z), torch.zeros_like(y), torch.zeros_like(y))
    actual, metrics = empty.solve()
    assert torch.equal(actual, a0) and metrics["lambda"] == 1e-12
    with pytest.raises(FloatingPointError):
        empty.add_batch(z * float("nan"), y, y)
    empty.zt.fill_(float("inf"))
    with pytest.raises(FloatingPointError):
        empty.solve()


def test_refit_effective_quantization_reports_and_preserves_down_bits():
    model = tiny()
    transforms(model)
    report = initialize_gptq(
        model,
        [{"input_ids": list(range(8, 40))}],
        "cpu",
        effective=True,
        rank_mix=True,
        output_refit=True,
        block_size=16,
    )
    assert len(report["parts"]) == 21
    fits = [p for p in report["parts"] if "reconstruction" in p]
    assert len(fits) == 6
    assert all(p["bits"] == 4 and p["part"] == "l1r" for p in fits)
    assert all(p["bits"] == 8 for p in report["parts"] if p["projection"] == "mlp.down_proj")
    assert max(c["fp32_relative_error"] for c in report["folding_checks"]) < 1e-5
    assert all(torch.isfinite(p).all() for p in model.parameters())
    with pytest.raises(ValueError, match="native original"):
        initialize_gptq(model, [{"input_ids": [1, 2]}], "cpu", effective=True)


def test_signed_mix_is_module_specific_orthogonal():
    h = signed_hadamard("model.layers.0.mlp.gate_proj", 64, "cpu")
    assert torch.equal(h @ h.T, torch.eye(64))
    assert torch.equal(h, signed_hadamard("model.layers.0.mlp.gate_proj", 64, "cpu"))
    assert not torch.equal(h, signed_hadamard("model.layers.1.mlp.gate_proj", 64, "cpu"))
