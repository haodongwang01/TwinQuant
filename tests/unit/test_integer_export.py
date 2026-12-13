"""Current training export and signed integer projection guarantees."""

import pytest
import torch
from tests.helpers import tiny, transforms, integer_projection
from twinquant.exporting.convert import export_native_linear
from twinquant.inference.linear import NativeInt4Linear
from twinquant.training.modeling import iter_linears


def _signed_codes(module, part, columns):
    packed = getattr(module, part + "_qweight")
    if module.weight_bits == 8:
        return packed[:, :columns]
    nibbles = torch.stack((packed & 15, packed >> 4), -1).flatten(1).to(torch.int16)
    return torch.where(nibbles >= 8, nibbles - 16, nibbles).to(torch.int8)[:, :columns]


def _dequantized(module, part, columns):
    scale = (
        getattr(module, part + "_scales").float().repeat_interleave(module.group_size, -1)[:, :columns]
    )
    return _signed_codes(module, part, columns).float() * scale


@pytest.mark.parametrize("mode", ["dynamic_lsq", "fixed"])
@pytest.mark.parametrize("group_size", [32, 64])
def test_native_export_preserves_effective_transforms_scales_and_codes(mode, group_size):
    model = tiny(group_size=group_size)
    transforms(model)
    with torch.no_grad():
        for _, module in iter_linears(model):
            scale = module._smooth_ref()() if module._smooth_ref else None
            a, b = module.factors(scale)
            e = torch.cat(
                [
                    module.residual_rows(
                        start, min(start + 32, module.out_features), scale
                    )
                    for start in range(0, module.out_features, 32)
                ]
            )
            values = {"l1r": a, "rtl2": b, "e": e}
            if mode == "fixed":
                for part, master in module._v12_weight_scale_masters.items():
                    master.qweight = master.packed_codes(values[part])
                    master.code_mode = "fixed"
                # Fixed codes must remain unchanged even if effective values move.
                module.weight.add_(0.03)
            expected = {
                part: module.quantize(value, part) for part, value in values.items()
            }
            result = export_native_linear(module)
            assert result.numerical_mode == "qwen"
            for part, value in expected.items():
                torch.testing.assert_close(
                    _dequantized(result, part, value.shape[1]), value, rtol=0, atol=0
                )
            if scale is not None:
                torch.testing.assert_close(result.smoothing, scale, rtol=0, atol=0)
            assert result.weight_bits == (8 if module.packed_weight_bits == 8 else 4)


@pytest.mark.parametrize("group_size", [32, 64])
def test_model_dtype_cast_preserves_scale_and_smoothing_values(group_size):
    model = tiny(group_size=group_size)
    transforms(model)
    source = model.model.layers[0].self_attn.q_proj
    result = export_native_linear(source)
    scales = result.e_scales.clone()
    smoothing = result.smoothing.clone()
    result.bfloat16()
    assert result.e_scales.dtype == torch.float16
    assert result.smoothing.dtype == torch.float32
    torch.testing.assert_close(result.e_scales, scales, rtol=0, atol=0)
    torch.testing.assert_close(result.smoothing, smoothing, rtol=0, atol=0)


@pytest.mark.parametrize(
    "field,value,reason",
    [
        ("train_act_bits", 8, "learned W4A4 or W8A8"),
        ("use_learned_scales", False, "learned W4A4 or W8A8"),
        ("_force_identity_qdq", True, "quantization disabled"),
        ("train_act_groupsize", 64, "GS32"),
        ("train_hidden_groupsize", 64, "GS32"),
        ("packed_lowrank_group_size", 64, "GS32"),
        ("packed_residual_group_size", 64, "GS32"),
        ("packed_lowrank_block_size", 2, "one scale per row"),
        ("packed_residual_block_size", 2, "one scale per row"),
    ],
)
def test_export_rejects_training_quantizers_outside_kernel_contract(
    field, value, reason
):
    source = tiny().model.layers[0].self_attn.q_proj
    setattr(source, field, value)
    with pytest.raises(ValueError, match=reason):
        export_native_linear(source)


@pytest.mark.gpu
@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize(
    "mode,dtype", [("packed", torch.float16), ("qwen", torch.bfloat16)]
)
@pytest.mark.parametrize("group_size", [32, 64])
def test_native_projection_fusion_and_batch_are_exact(bits, mode, dtype, group_size):
    torch.manual_seed(27)
    projection = integer_projection(bits, group_size=group_size).cuda()
    projection.numerical_mode = mode
    if mode == "qwen":
        projection.bias = None
        projection.smoothing = torch.rand(97, device="cuda") + 0.5
    x = torch.randn(3, 7, 97, device="cuda", dtype=dtype)
    with torch.no_grad():
        actual = projection(x)
        torch.testing.assert_close(
            actual, projection.forward_unfused(x), atol=0, rtol=0
        )
        torch.testing.assert_close(
            actual, torch.cat([projection(row[None]) for row in x]), atol=0, rtol=0
        )


@pytest.mark.gpu
@pytest.mark.parametrize("family", ["qwen3", "llama"])
@pytest.mark.parametrize("group_size", [32, 64])
def test_tiny_native_model_fused_and_unfused_match(family, group_size):
    from tests.helpers import effective

    model = effective(depth=1, family=family, group_size=group_size).cuda().eval()
    for name, module in list(iter_linears(model)):
        parent, _, leaf = name.rpartition(".")
        setattr(model.get_submodule(parent), leaf, export_native_linear(module))
    assert sum(isinstance(module, NativeInt4Linear) for module in model.modules()) == 7
    ids = torch.randint(0, model.config.vocab_size, (3, 17), device="cuda")
    with torch.no_grad():
        fused = model(ids, use_cache=False).logits
        for module in model.modules():
            if isinstance(module, NativeInt4Linear):
                module.forward = module.forward_unfused
        separate = model(ids, use_cache=False).logits
    assert torch.isfinite(fused).all()
    torch.testing.assert_close(fused, separate, rtol=0, atol=0)
