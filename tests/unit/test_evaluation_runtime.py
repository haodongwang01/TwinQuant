"""Numerical safeguards, artifact identity and weighted PPL aggregation."""

import pytest
import torch
from twinquant.evaluation.shards import merge_payloads, shard_samples, document_hash


def test_pinned_hash_reuse_rejects_replaced_weights(tmp_path):
    from twinquant.evaluation.profiles import (
        artifact_identity,
        artifact_records,
        remember_artifact,
    )

    weights = tmp_path / "weights.bin"
    weights.write_bytes(b"original")
    digest, records = artifact_identity(tmp_path), artifact_records(tmp_path)
    remember_artifact(tmp_path, digest, records)
    assert artifact_identity(tmp_path) == digest
    weights.write_bytes(b"modified")
    with pytest.raises(ValueError, match="changed"):
        remember_artifact(tmp_path, digest, records)
    assert artifact_identity(tmp_path) != digest


@pytest.mark.gpu
@pytest.mark.parametrize("family", ["llama", "qwen3"])
@pytest.mark.parametrize("lengths", [[11, 11], [15, 14, 17, 16], [33, 17, 1]])
def test_sequence_norm_preserves_reference_shapes_and_restores_on_failure(
    family, lengths
):
    from tests.helpers import deployment_model
    from twinquant.evaluation.numerics import SequenceLinears
    from twinquant.inference.llama import LlamaRMSNorm
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm

    cls = LlamaRMSNorm if family == "llama" else Qwen3RMSNorm
    model = deployment_model(depth=1, family=family).cuda().eval()
    model.probe_norm = cls(4096, eps=1e-6).cuda().half()
    torch.manual_seed(719)
    x = torch.randn(
        len(lengths), max(lengths), 4096, device="cuda", dtype=torch.float16
    )
    expected = [model.probe_norm(x[i : i + 1, :n]) for i, n in enumerate(lengths)]
    with pytest.raises(RuntimeError, match="injected"):
        with SequenceLinears(model).bind(lengths):
            actual = model.probe_norm(x)
            for i, n in enumerate(lengths):
                torch.testing.assert_close(
                    actual[i : i + 1, :n], expected[i], atol=0, rtol=0
                )
            raise RuntimeError("injected")
    assert "forward" not in model.probe_norm.__dict__


@pytest.mark.gpu
@pytest.mark.parametrize("explicit_mask", [False, True])
def test_sequence_attention_keeps_unpadded_arithmetic(explicit_mask):
    from twinquant.evaluation.numerics import SequenceAttention
    from torch.nn import functional as F

    torch.manual_seed(117)
    lengths = [173, 161, 11]
    q, k, v = [
        torch.randn(3, 192, 4, 128, device="cuda", dtype=torch.float16).transpose(1, 2)
        for _ in range(3)
    ]
    mask = (
        torch.ones(192, 192, device="cuda", dtype=torch.bool).tril()
        if explicit_mask
        else None
    )
    expected = [
        F.scaled_dot_product_attention(
            q[i : i + 1, :, :n],
            k[i : i + 1, :, :n],
            v[i : i + 1, :, :n],
            attn_mask=mask[:n, :n] if mask is not None else None,
            is_causal=mask is None,
        )
        for i, n in enumerate(lengths)
    ]
    original = F.scaled_dot_product_attention
    with SequenceAttention(lengths):
        actual = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, is_causal=mask is None
        )
    assert F.scaled_dot_product_attention is original
    for i, n in enumerate(lengths):
        torch.testing.assert_close(
            actual[i : i + 1, :, :n], expected[i], atol=0, rtol=0
        )


def test_ppl_shards_aggregate_likelihood_and_words():
    import math
    from lm_eval.api.metrics import weighted_perplexity

    class Task:
        eval_docs = [{"page": "word " * (i + 1)} for i in range(5)]

        def aggregation(self):
            return {"word_perplexity": weighted_perplexity}

    task = Task()
    payloads = []
    for index in range(2):
        samples, shard = shard_samples(task, "wikitext", f"{index}/2")
        records = []
        for i in samples["wikitext"]:
            records.append(
                dict(
                    doc_id=i,
                    doc=task.eval_docs[i],
                    doc_hash=document_hash(task.eval_docs[i]),
                    prompt_hash="prompt",
                    target_hash="target",
                    filter="none",
                    metrics=["word_perplexity"],
                    word_perplexity=(-float(i + 3), i + 1),
                )
            )
        score = weighted_perplexity([r["word_perplexity"] for r in records])
        payloads.append(
            (
                {
                    "results": {"wikitext": {"word_perplexity,none": score}},
                    "samples": {"wikitext": records},
                    "versions": {"wikitext": 1},
                    "configs": {"wikitext": {}},
                    "n-samples": {
                        "wikitext": {"original": 5, "effective": len(records)}
                    },
                },
                {"sample_shard": shard, "tasks": "wikitext", "limit": None},
            )
        )
    merged, _ = merge_payloads(payloads, task, "wikitext")
    assert merged["results"]["wikitext"]["word_perplexity,none"] == pytest.approx(
        math.exp(25 / 15)
    )
