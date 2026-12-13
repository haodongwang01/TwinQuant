from unittest.mock import patch
import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM
from twinquant.training.pipeline.config import TrainConfig
from twinquant.training.modeling import (
    adapt_model,
    iter_linears,
    qdq_context,
    attach_branch_references,
    reconstruction_positions,
)
from twinquant.training.stages.rotation.checkpoint import save_checkpoint, load_checkpoint
from twinquant.training.artifacts.prepared import save_prepared, load_prepared
from twinquant.training.stages.rotation.runner import RotationRunner


def fixture(down_bits=8):
    torch.manual_seed(29)
    config = Qwen3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        tie_word_embeddings=True,
        attention_dropout=0,
    )
    config._attn_implementation = "sdpa"
    model = adapt_model(Qwen3ForCausalLM(config).eval(), rank=64, down_bits=down_bits)
    for _, module in iter_linears(model):
        module.initialize_scales()
    return model


def branch_mean(model):
    return torch.stack(
        [m.branch_loss for _, m in iter_linears(model) if m.branch_loss is not None]
    ).mean()


@pytest.mark.parametrize("down_bits", [4, 8, 16])
def test_float_invariance_and_fixed_reference_survives_student_updates(down_bits):
    model = fixture(down_bits)
    attach_branch_references(model)
    with torch.no_grad():
        model.R1.weight.copy_(torch.linalg.qr(torch.randn(64, 64))[0])
        for layer in model.model.layers:
            layer.self_attn.R2.weight.copy_(torch.linalg.qr(torch.randn(32, 32))[0])
            layer.smooth_attn.log_delta.uniform_(-0.3, 0.3)
            layer.smooth_mlp.log_delta.uniform_(-0.3, 0.3)
        for _, module in iter_linears(model):
            module.R.Q.copy_(torch.linalg.qr(torch.randn(64, 64))[0])
            module.R.A.normal_(std=0.02)
            module.R.log_alpha.fill_(0.15)
    ids = torch.arange(12).reshape(1, -1)
    with torch.no_grad(), qdq_context(model, identity=True, branches=True):
        model(ids)
        assert branch_mean(model) < 1e-9
    module = model.model.layers[0].self_attn.q_proj
    target = module._branch_reference_l1.clone()
    with torch.no_grad():
        module.L1.mul_(1.2)
    attach_branch_references(model)  # Must never reset an established target.
    torch.testing.assert_close(module._branch_reference_l1, target, rtol=0, atol=0)
    with qdq_context(model, identity=True, branches=True):
        module(torch.randn(1, 9, 64))
        assert module.branch_loss > 0.01
    assert not any("_branch_reference" in name for name in model.state_dict())


def test_positions_skip_padding_and_do_not_advance_rng():
    rng = torch.get_rng_state()
    mask = torch.tensor([[1, 1, 0, 1, 0], [0, 1, 1, 1, 1]], dtype=torch.bool)
    assert reconstruction_positions(mask.shape, 2, "cpu", mask).tolist() == [0, 3, 6, 9]
    assert reconstruction_positions(mask.shape, 2, "cpu", torch.zeros_like(mask)).numel() == 0
    assert torch.equal(torch.get_rng_state(), rng)
    with pytest.raises(ValueError, match="positive"):
        reconstruction_positions((1, 2), 0, "cpu")


@pytest.mark.parametrize("gptq", [False, True])
def test_preserve_rotation_boundary_keeps_prepared_scales(tmp_path, gptq):
    model = fixture()
    if gptq:
        from twinquant.training.stages.gptq.calibrate import initialize_gptq

        initialize_gptq(model, [{"input_ids": list(range(32))}], "cpu")
    save_prepared(model, tmp_path / "prepared")
    with torch.no_grad():
        model.model.layers[0].self_attn.q_proj.R.A[0, 0] = 0.02
    expected_scales = {
        n: b.clone()
        for n, b in model.state_dict().items()
        if n.endswith(("log_scale", "initial_scale"))
    }
    save_checkpoint(
        tmp_path / "source", model, [], {"fingerprint": "preserve", "trained_layers": []}
    )
    run = object.__new__(RotationRunner)
    run.root, run.digest, run.device = tmp_path, "preserve", torch.device("cpu")
    from twinquant.training.pipeline.options import PipelineOptions

    run.config = TrainConfig(
        output_root=tmp_path, pipeline_options=PipelineOptions(rotation_steps=1)
    )
    run.state, run.model = {}, None
    run.save_state = lambda: None
    run.stage = lambda *a, **kw: {"passed": True, "checkpoint": str(tmp_path / "source")}
    with patch(
        "twinquant.training.stages.rotation.runner.initialize_scales", side_effect=AssertionError("scale reset")
    ):
        run.rotate()
    restored = load_prepared(tmp_path / "prepared", 8)
    load_checkpoint(run.state["rotated"], restored, fingerprint="preserve")
    for name, value in expected_scales.items():
        torch.testing.assert_close(restored.state_dict()[name], value, rtol=0, atol=0)
    assert restored.model.layers[0].self_attn.q_proj.R.A[0, 0] == 0.02
