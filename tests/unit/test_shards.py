from tests.helpers import Task, payload
import copy
import math
from unittest.mock import patch
import pytest
from twinquant.evaluation.shards import (
    parse_shard,
    merge_payloads,
)
from twinquant.evaluation.cli import eval_parser, resolve_eval


@pytest.mark.parametrize("count", [2, 3, 8])
def test_shards_reaggregate_raw_likelihood_not_mean_perplexity(count):
    task = Task()
    payloads = [payload(task, i, count) for i in range(count)]
    for result, _ in payloads:
        result["results"]["lambada_openai"]["sample_len"] = len(result["samples"]["lambada_openai"])
    result, meta = merge_payloads(payloads, task, "lambada_openai")
    unsharded, _ = payload(task, 0, 1)
    for metric in ("acc,none", "perplexity,none"):
        assert (
            result["results"]["lambada_openai"][metric]
            == unsharded["results"]["lambada_openai"][metric]
        )
    mean_ppl = sum(r["results"]["lambada_openai"]["perplexity,none"] for r, _ in payloads) / count
    assert not math.isclose(mean_ppl, result["results"]["lambada_openai"]["perplexity,none"])
    assert meta["sample_shard"]["merged"] and meta["sample_shard"]["coverage"] == 11
    assert result["n-samples"] == unsharded["n-samples"]
    assert result["results"]["lambada_openai"]["sample_len"] == 11


@pytest.mark.parametrize(
    "corruption",
    [
        "missing_shard",
        "duplicate_shard",
        "missing_doc",
        "duplicate_doc",
        "hash",
        "config",
        "model",
        "batch_policy",
        "batch_candidates",
        "metric",
    ],
)
def test_merge_rejects_incomplete_or_mixed_results(corruption):
    task = Task()
    pairs = [payload(task, i, 3) for i in range(3)]
    if corruption == "missing_shard":
        pairs.pop()
    elif corruption == "duplicate_shard":
        pairs[1] = copy.deepcopy(pairs[0])
    elif corruption == "missing_doc":
        pairs[0][0]["samples"]["lambada_openai"].pop()
    elif corruption == "duplicate_doc":
        pairs[0][0]["samples"]["lambada_openai"][1] = pairs[0][0]["samples"]["lambada_openai"][0]
    elif corruption == "hash":
        pairs[0][0]["samples"]["lambada_openai"][0]["doc_hash"] = "wrong"
    elif corruption == "config":
        pairs[0][0]["configs"]["lambada_openai"]["other"] = True
    elif corruption == "model":
        pairs[0][1]["deployment"]["manifest_sha256"] = "wrong"
    elif corruption == "batch_policy":
        pairs[0][1]["batch_search_policy"] = "wrong"
    elif corruption == "batch_candidates":
        pairs[0][1]["batch_candidates"] = [1, 2]
    else:
        pairs[0][0]["results"]["lambada_openai"]["acc,none"] = 0.123
    with pytest.raises(ValueError):
        merge_payloads(pairs, task, "lambada_openai")


def test_public_shard_default_and_validation():
    assert parse_shard("0/8") == (0, 8)
    for invalid in ("-1/8", "8/8", "0/0", "1", "a/b"):
        with pytest.raises(ValueError):
            parse_shard(invalid)
    from transformers import Qwen3Config
    base = ["--model-path", "/model", "--tasks", "arc_easy", "--output-path", "/tmp/result.json"]
    assert eval_parser().parse_args(base).sample_shard is None
    with patch("twinquant.evaluation.cli.model_config", return_value=Qwen3Config()):
        assert resolve_eval(eval_parser().parse_args(base + ["--sample-shard", "0/8"])).log_samples


def test_full_auditor_requires_real_merge_even_for_one_shard():
    from twinquant.evaluation.shards import require_full_coverage

    task = Task()
    result, meta = payload(task, 0, 1)
    with pytest.raises(ValueError, match="unmerged"):
        require_full_coverage(result, meta, {"lambada_openai"})
    result, meta = merge_payloads([(result, meta)], task, "lambada_openai")
    require_full_coverage(result, meta, {"lambada_openai"})
    result["samples"]["lambada_openai"].pop()
    with pytest.raises(ValueError, match="coverage"):
        require_full_coverage(result, meta, {"lambada_openai"})
