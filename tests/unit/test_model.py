import copy
import hashlib
import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM
from twinquant.adapters import ModelLayout
from twinquant.training.modeling import adapt_model, iter_linears, qdq_context
from twinquant.training.stages.rotation.distributed import configure_trainables, build_optimizers
from twinquant.training.stages.rotation.checkpoint import save_checkpoint, load_checkpoint
from twinquant.training.artifacts.prepared import load_prepared, save_prepared


def tiny_model():
    config = Qwen3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        tie_word_embeddings=True,
    )
    config._attn_implementation = "eager"
    return Qwen3ForCausalLM(config).eval()


@pytest.mark.parametrize(
    "hidden,intermediate,heads,depth,tied,qwidth",
    [
        (2560, 9728, 32, 36, True, 4096),
        (4096, 12288, 32, 36, False, 4096),
        (5120, 25600, 64, 64, False, 8192),
    ],
)
def test_layout_uses_explicit_head_dim(hidden, intermediate, heads, depth, tied, qwidth):
    config = Qwen3Config(
        hidden_size=hidden,
        intermediate_size=intermediate,
        num_attention_heads=heads,
        num_key_value_heads=8,
        head_dim=128,
        num_hidden_layers=depth,
        tie_word_embeddings=tied,
    )
    layout = ModelLayout.from_config(config)
    assert layout.shapes()["self_attn.q_proj"] == (qwidth, hidden)
    assert layout.shapes()["self_attn.o_proj"] == (hidden, qwidth)
    assert layout.anchors == tuple(i * (depth - 1) // 4 for i in range(5))


def test_native_parity_with_norms_rotations_and_smooth_scale():
    torch.manual_seed(10)
    reference = tiny_model()
    with torch.no_grad():
        for name, module in reference.named_modules():
            if "norm" in name and hasattr(module, "weight"):
                module.weight.uniform_(0.5, 1.5)
    embedding = reference.model.embed_tokens.weight.detach().clone()
    model = adapt_model(copy.deepcopy(reference), rank=16)
    with torch.no_grad():
        model.R1.weight.copy_(torch.linalg.qr(torch.randn(64, 64))[0])
        for layer in model.model.layers:
            layer.self_attn.R2.weight.copy_(torch.linalg.qr(torch.randn(32, 32))[0])
            layer.smooth_attn.log_delta.uniform_(-0.5, 0.5)
            layer.smooth_mlp.log_delta.uniform_(-0.5, 0.5)
    ids = torch.randint(0, 128, (2, 11))
    with torch.no_grad(), qdq_context(model, identity=True):
        expected = reference(ids).logits
        actual = model(ids).logits
        embedded = model(inputs_embeds=model.get_input_embeddings()(ids)).logits
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(embedded, expected, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(model.model.embed_tokens.weight, embedding, atol=0, rtol=0)
    assert not model.config.tie_word_embeddings
    assert model.lm_head.weight is not model.model.embed_tokens.weight
    names = [name for name, _ in model.named_parameters(remove_duplicate=False)]
    assert names.count("R1.weight") == 1
    assert len(names) == len(set(id(p) for p in model.parameters()))


def test_prepared_and_incremental_checkpoint_roundtrip(tmp_path):
    torch.manual_seed(20)
    model = adapt_model(tiny_model(), rank=64)
    for _, module in iter_linears(model):
        module.initialize_scales()
    save_prepared(model, tmp_path / "prepared")
    prepared_file = tmp_path / "prepared/layer_000.pt"
    base_hash = hashlib.sha256(prepared_file.read_bytes()).hexdigest()
    restored = load_prepared(tmp_path / "prepared", 8)
    # The production base uses BF16 native weights; this fixture is FP32.
    restored.float()
    rates = configure_trainables(restored, "rotate")
    optimizers = build_optimizers(restored, rates)
    ids = torch.randint(0, 128, (1, 12))
    with qdq_context(restored):
        restored(ids, labels=ids).loss.backward()
    for optimizer in optimizers:
        optimizer.step()
    save_checkpoint(
        tmp_path / "checkpoint",
        restored,
        optimizers,
        {"fingerprint": "test", "trained_layers": [], "stage_name": "rotate", "stage_step": 1},
    )
    expected = {n: p.detach().clone() for n, p in restored.named_parameters() if n in rates}
    with torch.no_grad():
        for name, p in restored.named_parameters():
            if name in rates:
                p.add_(1)
    load_checkpoint(
        tmp_path / "checkpoint",
        restored,
        fingerprint="test",
        optimizers=optimizers,
        restore_rng=True,
    )
    for name, p in restored.named_parameters():
        if name in expected:
            torch.testing.assert_close(p, expected[name], rtol=0, atol=0)
    assert hashlib.sha256(prepared_file.read_bytes()).hexdigest() == base_hash
    with pytest.raises(ValueError, match="fingerprint"):
        load_checkpoint(tmp_path / "checkpoint", restored, fingerprint="wrong")


def test_anchor_schedule_global_batch_preserves_three_to_one_mix():
    from twinquant.data.recipe import DataRecipe
    from twinquant.training.stages.data import anchor_index

    recipe = DataRecipe()
    single = [anchor_index(step * 2 + micro, recipe) for step in range(8) for micro in range(2)]
    distributed = [anchor_index(step * 2 + rank, recipe) for step in range(8) for rank in range(2)]
    assert single == distributed
    assert sum(i >= recipe.wiki_train_blocks for i in single) == 4


def test_packed_training_cache_is_exact_and_recovery_bypasses_it():
    from twinquant.training.modeling import training_cache

    model = adapt_model(tiny_model(), rank=16)
    for _, module in iter_linears(model):
        module.initialize_scales()
    model.eval()
    ids = torch.randint(0, 128, (1, 12))
    with torch.no_grad(), qdq_context(model):
        expected = model(ids).logits
    with torch.no_grad(), qdq_context(model, recovered_layer=1):
        recovered = model(ids).logits
    with torch.no_grad(), training_cache(model):
        with qdq_context(model):
            first = model(ids).logits
            cached = model(ids).logits
        with qdq_context(model, recovered_layer=1):
            actual_recovered = model(ids).logits
        for _, module in iter_linears(model):
            assert module._training_residual_cache
            for codes, scales in module._training_residual_cache.values():
                assert codes.dtype in (torch.int8, torch.uint8)
                assert scales.dtype == torch.float16
    torch.testing.assert_close(first, expected, rtol=0, atol=0)
    torch.testing.assert_close(cached, expected, rtol=0, atol=0)
    torch.testing.assert_close(actual_recovered, recovered, rtol=0, atol=0)
    assert all(m._training_residual_cache is None for _, m in iter_linears(model))
