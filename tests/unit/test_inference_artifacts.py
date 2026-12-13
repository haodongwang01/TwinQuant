"""Standalone deployment integrity, relocation and numerical round trips."""

import json
import shutil

import pytest
import torch

from tests.helpers import deployment_model, tokenizer
from twinquant.inference.artifacts import load_inference, read_manifest, save_inference
from twinquant.inference.linear import NativeInt4Linear


@pytest.fixture(params=[("qwen3", 32), ("llama", 32), ("qwen3", 64), ("llama", 64)])
def deployment(request, tmp_path):
    model = deployment_model(request.param[0], group_size=request.param[1])
    path = tmp_path / "deployment"
    save_inference(model, tokenizer(), path)
    return model, path


def test_deployment_preserves_codes_scales_and_nonpersistent_buffers(deployment):
    original, path = deployment
    restored = load_inference(path)
    for name, module in original.named_modules():
        if isinstance(module, NativeInt4Linear):
            actual = restored.get_submodule(name)
            assert actual.specification() == module.specification()
            for key, value in module.state_dict().items():
                assert torch.equal(actual.state_dict()[key], value), (name, key)
    assert torch.equal(
        original.model.rotary_emb.inv_freq, restored.model.rotary_emb.inv_freq
    )
    assert not any(t.is_meta for t in (*restored.parameters(), *restored.buffers()))
    assert not any(p.requires_grad for p in restored.parameters())
    assert all("pipeline" not in type(m).__module__ for m in restored.modules())


def test_deployment_relocates_without_source_files(deployment, tmp_path, monkeypatch):
    _, path = deployment
    from transformers import AutoTokenizer
    from twinquant.evaluation.profiles import artifact_identity, tokenizer_identity

    expected = artifact_identity(path), tokenizer_identity(path)
    moved = tmp_path / "offline" / "model"
    moved.parent.mkdir()
    shutil.move(path, moved)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    restored = load_inference(moved)
    assert restored.deployment_metadata["format"] == "twinquant_inference_v1"
    assert (
        AutoTokenizer.from_pretrained(moved, local_files_only=True).get_vocab()
        == tokenizer().get_vocab()
    )
    assert (artifact_identity(moved), tokenizer_identity(moved)) == expected
    assert not path.exists()


@pytest.mark.parametrize(
    "field,value",
    [
        ("format", "old"),
        ("layout_version", "old"),
        ("dtype", "float32"),
        ("layers", []),
    ],
)
def test_deployment_rejects_unknown_contract(deployment, field, value):
    _, path = deployment
    manifest = read_manifest(path)
    manifest[field] = value
    (path / "twinquant.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        load_inference(path)


def test_deployment_rejects_corrupt_or_missing_shards_and_dtype_changes(deployment):
    _, path = deployment
    with pytest.raises(ValueError, match="dtype"):
        load_inference(path, dtype=torch.float16)
    manifest = read_manifest(path)
    shard = path / manifest["layers"][0]["file"]
    content = bytearray(shard.read_bytes())
    content[-1] ^= 1
    shard.write_bytes(content)
    with pytest.raises(ValueError, match="checksum"):
        load_inference(path)
    shard.unlink()
    with pytest.raises(FileNotFoundError):
        load_inference(path)


def test_old_checkpoint_is_not_automatically_converted(tmp_path):
    (tmp_path / "int4_config.json").write_text("{}")
    with pytest.raises(ValueError, match="standalone"):
        load_inference(tmp_path)


@pytest.mark.gpu
@torch.no_grad()
def test_deployment_cuda_reload_preserves_logits_and_graph(deployment):
    from twinquant.evaluation.graph import ExactGraph

    original, path = deployment
    original.cuda()
    restored = load_inference(path, device="cuda")
    ids = torch.arange(8, 29, device="cuda").reshape(3, 7)
    expected = original(ids, use_cache=False).logits

    def call(x):
        return restored(x, use_cache=False).logits

    assert torch.equal(call(ids), expected)
    runner = ExactGraph(restored, call, min_calls=1, headroom_bytes=0)
    try:
        assert torch.equal(runner(ids), expected)
        assert torch.equal(runner(ids + 1), call(ids + 1))
        assert runner.stats().get("replays", 0) > 0
    finally:
        runner.clear()


@pytest.mark.gpu
@torch.no_grad()
def test_integer_deployment_scores_preserve_arbitrary_batches(deployment):
    pytest.importorskip("lm_eval")
    from twinquant.evaluation.scoring import BatchedLM

    _, path = deployment
    model = load_inference(path, device="cuda")
    args = dict(pretrained=model, tokenizer=tokenizer(), device="cuda:0", max_length=32)
    requests = [(None, [i + 8] * (9 + i % 4), [9, 10]) for i in range(70)]
    reference = BatchedLM(**args, batch_size=1, scoring="reference")
    expected = reference._loglikelihood_tokens(requests, disable_tqdm=True)
    for batch in (1, 2, 3, 4, 7, 8, 16, 32, 64, "auto"):
        scorer = BatchedLM(**args, batch_size=batch, scoring="streamed")
        actual = scorer._loglikelihood_tokens(requests, disable_tqdm=True)
        assert actual == expected, batch
        assert scorer.scored_requests == len(requests)


@pytest.mark.gpu
@torch.no_grad()
@pytest.mark.parametrize("group_size", [32, 64])
def test_deployment_two_gpu_layer_placement_preserves_scores(tmp_path, group_size):
    if torch.cuda.device_count() < 2:
        pytest.skip("Two CUDA devices are required")
    pytest.importorskip("lm_eval")
    from twinquant.evaluation.parallel import place_evaluation_model
    from twinquant.evaluation.scoring import BatchedLM
    for family in ("qwen3", "llama"):
        model = deployment_model(family, depth=2, group_size=group_size)
        path = tmp_path / family
        save_inference(model, tokenizer(), path)
        single = load_inference(path, device="cuda:0")
        distributed = place_evaluation_model(load_inference(path), ["cuda:0", "cuda:1"])
        requests = [(None, [i + 8] * (9 + i % 4), [9, 10]) for i in range(7)]
        options = dict(
            tokenizer=tokenizer(),
            device="cuda:0",
            max_length=32,
            batch_size=3,
            scoring="streamed",
        )
        reference = BatchedLM(pretrained=single, **options)
        placed = BatchedLM(pretrained=distributed, **options)
        expected = reference._loglikelihood_tokens(requests, disable_tqdm=True)
        assert placed._loglikelihood_tokens(requests, disable_tqdm=True) == expected
        assert next(distributed.model.layers[0].parameters()).device.index == 0
        assert next(distributed.model.layers[1].parameters()).device.index == 1
