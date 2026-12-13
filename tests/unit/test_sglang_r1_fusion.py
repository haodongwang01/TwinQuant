"""R1 algebra, original-coordinate inputs and qualification fail-closed behavior."""
import json
import pytest
import torch

from tests.sglang_helpers import checkpoint
from twinquant.integrations.sglang.model import PackedDecoder, RotatedLMHead
from twinquant.integrations.sglang import r1_fusion as r1


@pytest.mark.parametrize('mode', ['none', 'embedding', 'embedding_head'])
def test_boundary_algebra_and_external_inputs(mode):
    cp = checkpoint()
    original = cp.read({})
    model = PackedDecoder(cp, device='cpu', load_layers=False, r1_fusion=mode)
    ids = torch.tensor([0, 1023, 1024, 1026, 7])
    pos = torch.arange(len(ids))
    external = original['model.embed_tokens.weight'][ids]
    rotated = (external.float() @ original['R1.weight']).bfloat16()
    expected = model.norm(rotated)
    assert torch.equal(model(ids, pos, None), expected)
    assert torch.equal(model(ids, pos, None, input_embeds=external), expected)
    folded_head = (original['lm_head.weight'].float() @ original['R1.weight']).bfloat16()
    assert isinstance(model.lm_head, RotatedLMHead) == (mode != 'embedding_head')
    assert torch.equal(model.lm_head.weight, folded_head if mode == 'embedding_head' else original['lm_head.weight'])
    assert model.r1_identity['preparation_scratch_bound_bytes'] <= r1.SCRATCH_LIMIT
    with pytest.raises(RuntimeError, match='immutable'):
        r1.prepare(model, mode)


@pytest.mark.parametrize('options', [{'rotation': False}, {'tied': True}, {'coordinates': 'original'}])
def test_reject_unsupported_folding_contract(options):
    with pytest.raises(ValueError, match='effective untied'):
        PackedDecoder(checkpoint(**options), device='cpu', load_layers=False, r1_fusion='embedding')


def test_fold_is_in_place_bounded_and_restores_tf32():
    weight = torch.randn(1027, 8).bfloat16()
    rotation = torch.randn(8, 8)
    expected = (weight.float() @ rotation).bfloat16()
    pointer = weight.data_ptr()
    previous = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        r1.fold_weight_(weight, rotation)
        assert torch.backends.cuda.matmul.allow_tf32
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous
    assert weight.data_ptr() == pointer and torch.equal(weight, expected)
    with pytest.raises(ValueError, match='Nonfinite'):
        r1.fold_weight_(weight, rotation.fill_(float('nan')))


def test_resolve_auto_and_development_gates():
    eager_ctx = {'execution_profile': 'eager'}
    assert r1.resolve('auto', eager_ctx)['effective'] == 'none'
    assert r1.resolve('auto', eager_ctx)['qualified'] is False
    with pytest.raises(ValueError, match='development'):
        r1.resolve('embedding', eager_ctx)
    assert r1.resolve('embedding', eager_ctx, development=True)['effective'] == 'embedding'
    assert r1.resolve('embedding_head', {'execution_profile': 'service'}, development=True)['effective'] == 'embedding_head'

    adaptive_ctx = {'execution_profile': 'adaptive'}
    selection = r1.resolve('auto', adaptive_ctx, foldable=True)
    assert selection['effective'] == 'embedding_head' and selection['qualified'] is True
    assert r1.resolve('auto', adaptive_ctx, foldable=False)['effective'] == 'none'
    with pytest.raises(ValueError, match='differs'):
        r1.verify_loaded({'effective': 'none'}, selection)
    verified = r1.verify_loaded({'effective': 'embedding_head'}, selection)
    assert verified['requested'] == 'auto' and verified['qualified'] is True


def test_engine_and_evaluation_cli_thread_modes(monkeypatch):
    from twinquant.integrations.sglang import engine
    cp = checkpoint()
    cp.path, cp.manifest_hash, cp.config_hash, cp.architecture = '/fake', 'manifest', 'config', 'TwinQuantQwen3ForCausalLM'
    monkeypatch.setattr(engine, 'Checkpoint', lambda _: cp)
    options = engine.engine_options('/fake', r1_fusion='embedding_head', _development=True,
                                    attention_backend='flashinfer')
    selection = json.loads(options['json_model_override_args'])['_twinquant_r1_fusion']
    assert selection['requested'] == selection['effective'] == 'embedding_head'
    decoded = engine.engine_options('/fake', r1_fusion='embedding', execution_profile='decode_graph', _development=True)
    assert json.loads(decoded['json_model_override_args'])['_twinquant_r1_fusion']['effective'] == 'embedding'
