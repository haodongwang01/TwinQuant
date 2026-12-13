from unittest.mock import patch
import pytest
import torch
from twinquant.training.quantization.gptq import GPTQ
from twinquant.training.quantization.reference import symmetric_quant_qdq
from twinquant.training.quantization.scales import LearnedPackedScaleMaster


@pytest.mark.parametrize("bits", [4, 8])
def test_diagonal_hessian_matches_rounding_and_master_survives_qat(bits):
    torch.manual_seed(3)
    weights = torch.randn(7, 40)
    gptq = GPTQ(40, "cpu", block_size=7)
    gptq.add_batch(torch.eye(40))
    result = gptq.quantize(weights, bits=bits)
    expected = symmetric_quant_qdq(weights, bits=bits, group_size=32)
    torch.testing.assert_close(result.weight, expected, rtol=0, atol=0)
    master = LearnedPackedScaleMaster(
        result.master,
        bits=bits,
        group_size=32,
        initial_scale=result.scales,
        code_mode="dynamic_lsq",
    )
    torch.testing.assert_close(master(result.master), result.weight, rtol=0, atol=0)
    master(result.master).square().sum().backward()
    assert torch.isfinite(master.log_scale.grad).all()
    assert torch.count_nonzero(master.log_scale.grad) > 0


def test_hessian_error_feedback_improves_correlated_inputs_and_blocking_is_consistent():
    torch.manual_seed(1)
    x = torch.randn(512, 4) @ torch.randn(4, 32) + 0.02 * torch.randn(512, 32)
    weights = torch.randn(8, 32)
    reference = symmetric_quant_qdq(weights, bits=4, group_size=32)
    outputs = []
    for block_size in (8, 32):
        gptq = GPTQ(32, "cpu", block_size=block_size)
        gptq.add_batch(x[:17])
        gptq.add_batch(x[17:])
        torch.testing.assert_close(gptq.hessian, 2 * x.T @ x / len(x))
        outputs.append(gptq.quantize(weights).weight)
    torch.testing.assert_close(outputs[0], outputs[1], rtol=0, atol=0)
    assert ((x @ (weights - outputs[0]).T) ** 2).mean() < (
        (x @ (weights - reference).T) ** 2
    ).mean() / 2


def test_dead_channels_and_invalid_calibration_are_explicit():
    gptq = GPTQ(32, "cpu")
    with pytest.raises(ValueError, match="requires calibration"):
        gptq.quantize(torch.randn(2, 32))
    gptq.add_batch(torch.zeros(2, 32))
    result = gptq.quantize(torch.randn(2, 32))
    assert result.dead_columns == 32
    assert torch.count_nonzero(result.weight) == 0
    with pytest.raises(RuntimeError, match="after GPTQ"):
        gptq.add_batch(torch.ones(2, 32))
    with pytest.raises(ValueError, match="positive"):
        GPTQ(32, "cpu", damp=0)


def test_inverse_roundoff_fallback_preserves_hessian_and_gptq_objective():
    torch.manual_seed(23)
    inputs = torch.randn(256, 4) @ torch.randn(4, 32)
    weights = torch.randn(8, 32)
    collector = GPTQ(32, "cpu")
    collector.add_batch(inputs)
    hessian = collector.hessian.double().clone()
    hessian.diagonal().add_(collector.damp * hessian.diagonal().mean())
    # Reproduce the observed failure after a successful Hessian Cholesky.
    with patch("torch.cholesky_inverse", return_value=-torch.eye(32)):
        result = collector.quantize(weights)
    assert collector.factorization == "reverse_cholesky_float32"
    factor = collector.inverse_factor.double()
    torch.testing.assert_close(factor.T @ factor, torch.linalg.inv(hessian), rtol=2e-4, atol=2e-4)
    assert torch.count_nonzero(factor.tril(-1)) == 0
    assert (factor.diag() > 0).all()
    rtn = symmetric_quant_qdq(weights, bits=4, group_size=32)
    assert ((inputs @ (weights - result.weight).T) ** 2).mean() < (
        (inputs @ (weights - rtn).T) ** 2
    ).mean()
    master = LearnedPackedScaleMaster(
        result.master, bits=4, group_size=32, initial_scale=result.scales, code_mode="dynamic_lsq"
    )
    torch.testing.assert_close(master(result.master), result.weight, rtol=0, atol=0)
