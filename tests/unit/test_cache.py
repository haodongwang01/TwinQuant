"""Frozen training caches preserve values, gradients and mutation boundaries."""

from tests.helpers import tiny, transforms
import pytest
import torch
from twinquant.training.modeling import training_cache, qdq_context, iter_linears
from twinquant.training.stages.gptq.reconstruction import fold_layer


@pytest.mark.parametrize("effective", [False, True])
def test_cached_logits_exact_and_state_unchanged(effective):
    model = tiny().eval()
    transforms(model)
    if effective:
        fold_layer(model.model.layers[0], 0)
        model.config.weight_coordinates = "effective"
    before = {k: v.clone() for k, v in model.state_dict().items()}
    ids = torch.arange(8, 25)[None]
    with torch.no_grad(), qdq_context(model):
        expected = model(ids).logits
        with training_cache(model, dense=True) as info:
            for _ in range(2):
                torch.testing.assert_close(model(ids).logits, expected, rtol=0, atol=0)
            assert all(
                m._training_weight_cache.builds == 1 for _, m in iter_linears(model)
            )
            with qdq_context(model, identity=True):
                identity = model(ids).logits
        with qdq_context(model, identity=True):
            torch.testing.assert_close(model(ids).logits, identity, rtol=0, atol=0)
    assert info["materialized_bytes"] > 0
    assert all(
        getattr(m, "_training_weight_cache", None) is None
        for _, m in iter_linears(model)
    )
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())


def test_cache_refreshes_after_weight_scale_and_shared_transform_updates():
    model = tiny().eval()
    m = model.model.layers[0].mlp.gate_proj
    x = torch.randn(2, 11, m.in_features).bfloat16()
    with torch.no_grad(), qdq_context(model), training_cache(model, dense=True):
        m(x)
        for target in (
            m.L1,
            m.weight,
            m._v12_weight_scale_masters["e"].log_scale,
            model.R1.weight,
            model.model.layers[0].smooth_mlp.log_delta,
        ):
            target.add_(0.001)
            actual = m(x)
            cache = m._training_weight_cache
            m._training_weight_cache = None
            expected = m(x)
            m._training_weight_cache = cache
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert m._training_weight_cache.builds == 6
        with pytest.raises(ValueError, match="disagree"):
            from twinquant.training.modeling.cache import frozen_weight_cache

            with frozen_weight_cache(model, training=True):
                pass


def test_gradients_bypass_cache_and_context_cleans_up_after_error():
    model = tiny().eval()
    m = model.model.layers[0].mlp.down_proj
    with pytest.raises(RuntimeError, match="sentinel"):
        with training_cache(model, dense=True):
            with torch.no_grad():
                m(torch.randn(1, 7, m.in_features).bfloat16())
            m.train()
            x = torch.randn(1, 7, m.in_features, requires_grad=True)
            # FP32 input also exercises alternate cache dtype safety.
            m(x).float().sum().backward()
            assert x.grad is not None and torch.isfinite(x.grad).all()
            assert m._training_weight_cache.key is None
            raise RuntimeError("sentinel")
    assert m._training_weight_cache is None
    model.train()
    with pytest.raises(ValueError, match="frozen|eval"):
        with training_cache(model, dense=True):
            pass


def test_training_validation_cache_preserves_precision_and_batch_layout():
    model = tiny().eval()
    x = torch.arange(10, 34).reshape(2, 12)
    with torch.no_grad(), qdq_context(model):
        expected = model(x).logits
        with training_cache(model, dense=True):
            actual = model(x).logits
            for _, m in iter_linears(model):
                assert m._training_weight_cache.a.dtype == torch.float16
                assert (
                    m._training_weight_cache.b.dtype
                    == m._training_weight_cache.e.dtype
                    == torch.bfloat16
                )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
