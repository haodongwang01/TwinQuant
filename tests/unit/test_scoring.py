"""Likelihood semantics, finite batch selection and family-independent execution."""

from types import SimpleNamespace

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM
from lm_eval.models.huggingface import HFLM

from tests.helpers import deployment_model, native_model, tokenizer
from twinquant.evaluation.config import AUTO_BATCH_CANDIDATES, EvalConfig, parse_batch_size
from twinquant.evaluation.batching import BatchSearch
from twinquant.evaluation.scoring import BatchedLM


@pytest.mark.parametrize(
    "value,expected", [(1, 1), (65, 65), ("7", 7), ("auto", "auto")]
)
def test_batch_configuration(value, expected):
    assert parse_batch_size(value) == expected
    assert EvalConfig(batch_size=value).batch_size == expected
    assert EvalConfig().batch_size == "auto"


@pytest.mark.parametrize(
    "value", [0, -1, "auto:1", "auto:4", "auto:0", "auto:1.5", "auto:foo", "1.5", True]
)
def test_invalid_batch_configuration(value):
    with pytest.raises(ValueError):
        parse_batch_size(value)


@pytest.mark.parametrize(
    "capacity,count,expected",
    [(1, 99, 1), (3, 99, 2), (63, 99, 32), (999, 99, 64), (999, 7, 4)],
)
def test_auto_uses_only_descending_presets(capacity, count, expected):
    search = BatchSearch(torch.nn.Linear(1, 1))
    calls = []

    def score(groups):
        calls.append(len(groups))
        if len(groups) > capacity:
            raise torch.OutOfMemoryError("Injected memory limit")
        return [index for _, index in groups]

    groups = [([8, 9], index) for index in range(count)]
    assert search.find(score, groups) == expected
    assert calls == sorted(set(calls), reverse=True)
    assert len(calls) <= 7 and set(calls) <= set(AUTO_BATCH_CANDIDATES)
    assert calls[-1] == expected and max(calls) <= count
    assert search.take_result(expected) == list(range(expected))
    assert search.take_result(expected) is None


def test_batch_one_failure_and_empty_queue():
    search = BatchSearch(torch.nn.Linear(1, 1))

    def score(groups):
        raise torch.OutOfMemoryError("No memory available")

    with pytest.raises(torch.OutOfMemoryError, match="batch-size 1"):
        search.find(score, [([8], i) for i in range(99)])
    assert [a["batch"] for a in search.attempts] == list(
        reversed(AUTO_BATCH_CANDIDATES)
    )
    with pytest.raises(ValueError, match="at least one"):
        search.find(score, [])


def test_selector_checks_headroom_on_every_device(monkeypatch):
    from twinquant.evaluation import batching

    search = BatchSearch(torch.nn.Linear(1, 1))
    search.devices = ["cuda:0", "cuda:1"]
    search.peaks = {device: 0 for device in search.devices}
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda _: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda _: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _: 0)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _: 0)
    monkeypatch.setattr(batching, "headroom", lambda _: 10)
    monkeypatch.setattr(batching, "release_temporaries", lambda _: None)
    current = [None]
    checked = []

    def free(device):
        checked.append((current[0], device))
        return (0 if device == "cuda:1" and current[0] > 2 else 100, 100)

    monkeypatch.setattr(torch.cuda, "mem_get_info", free)

    def score(groups):
        current[0] = len(groups)
        return groups

    assert search.find(score, [([8], i) for i in range(64)]) == 2
    assert all((n, d) in checked for n in (64, 32, 16, 8, 4, 2) for d in search.devices)


@pytest.mark.parametrize("family", ["qwen3", "llama"])
def test_scoring_matches_harness_for_padding_truncation_and_shared_context(family):
    torch.set_num_threads(4)
    model = native_model(family)
    model.config.use_cache = False
    args = dict(
        pretrained=model,
        tokenizer=tokenizer(),
        device="cpu",
        max_length=32,
        batch_size=3,
    )
    requests = [
        (("a", "b"), [8, 9], [10, 11]),
        (("c", "d"), [8, 9, 10], [12]),
        (("e", "f"), list(range(8, 58)), [59, 60, 61]),
        (("g", "h"), [8], list(range(10, 28))),
    ]
    with torch.no_grad():
        # Stock 0.4.12's context cache gathers the first positions for a
        # shorter continuation sharing another request's decoder input.
        # Independent scoring is the oracle for this boundary case.
        expected = HFLM(**args, logits_cache=False)._loglikelihood_tokens(
            requests, disable_tqdm=True
        )
        for mode in ("reference", "streamed"):
            lm = BatchedLM(**args, scoring=mode)
            actual = lm._loglikelihood_tokens(requests, disable_tqdm=True)
            assert [x[1] for x in actual] == [x[1] for x in expected]
            torch.testing.assert_close(
                torch.tensor(actual)[:, 0],
                torch.tensor(expected)[:, 0],
                atol=1e-4,
                rtol=0,
            )
            rolling = [SimpleNamespace(args=(" ".join(map(str, range(8, 88))),))]
            a = lm.loglikelihood_rolling(rolling, disable_tqdm=True)
            b = HFLM(**args).loglikelihood_rolling(rolling, disable_tqdm=True)
            assert a == pytest.approx(b, abs=1e-4)


def test_auto_batch_retry_commits_every_request_once(monkeypatch):
    model = native_model()
    lm = BatchedLM(
        pretrained=model,
        tokenizer=tokenizer(),
        device="cpu",
        max_length=32,
        batch_size="auto",
        scoring="streamed",
    )
    requests = [((str(i), "answer"), [8, i + 10], [9]) for i in range(70)]
    monkeypatch.setattr(lm.search, "find", lambda *args: 64)
    seen = []

    def score(groups):
        if len(groups) > 7:
            raise torch.OutOfMemoryError("Injected transient pressure")
        seen.extend(index for _, members in groups for index, _ in members)
        return [(-float(index), False) for _, members in groups for index, _ in members]

    monkeypatch.setattr(lm, "score", score)
    result = lm._loglikelihood_tokens(requests, disable_tqdm=True)
    assert result == [(-float(i), False) for i in range(70)]
    assert sorted(seen) == list(range(70))
    assert lm.oom_retries > 0


def test_successful_probe_answers_are_reused_without_duplicate_commits(monkeypatch):
    model = native_model()
    lm = BatchedLM(
        pretrained=model,
        tokenizer=tokenizer(),
        device="cpu",
        max_length=32,
        batch_size="auto",
    )
    calls, commits = [], []

    def score(groups):
        calls.append(len(groups))
        return [(-float(index), False) for _, members in groups for index, _ in members]

    monkeypatch.setattr(lm, "score", score)
    monkeypatch.setattr(
        lm.cache_hook, "add_partial", lambda _kind, key, value: commits.append(key)
    )
    requests = [((str(i), "answer"), [8, i + 10], [9]) for i in range(70)]
    assert lm._loglikelihood_tokens(requests, disable_tqdm=True) == [
        (-float(i), False) for i in range(70)
    ]
    assert len(commits) == len(set(commits)) == 70
    assert calls == [64, 6]
    assert lm.reused_probe_batches == 1


@pytest.mark.parametrize("batch", [3, 65])
def test_fixed_batch_skips_probes_and_reports_oom(batch, monkeypatch):
    lm = BatchedLM(
        pretrained=native_model(),
        tokenizer=tokenizer(),
        device="cpu",
        max_length=32,
        batch_size=batch,
    )
    monkeypatch.setattr(
        lm.search, "find", lambda *args: pytest.fail("Fixed batches must not probe")
    )
    calls = []

    def score(groups):
        calls.append(len(groups))
        return [(-float(i), False) for _, members in groups for i, _ in members]

    monkeypatch.setattr(lm, "score", score)
    requests = [(None, [8, i + 10], [9]) for i in range(70)]
    assert lm._loglikelihood_tokens(requests, disable_tqdm=True) == [
        (-float(i), False) for i in range(70)
    ]
    assert calls == [batch] * (70 // batch) + ([70 % batch] if 70 % batch else [])

    def fail(groups):
        raise torch.OutOfMemoryError("Fixed batch cannot fit")

    monkeypatch.setattr(lm, "score", fail)
    with pytest.raises(torch.OutOfMemoryError):
        lm._loglikelihood_tokens(requests, disable_tqdm=True)
    assert lm.oom_retries == 0


def test_tail_oom_uses_preset_below_actual_size(monkeypatch):
    lm = BatchedLM(
        pretrained=native_model(),
        tokenizer=tokenizer(),
        device="cpu",
        max_length=32,
        batch_size="auto",
    )
    calls, commits = [], []

    def score(groups):
        calls.append(len(groups))
        if len(groups) == 10:
            raise torch.OutOfMemoryError("Tail pressure")
        return [(-float(i), False) for _, members in groups for i, _ in members]

    monkeypatch.setattr(lm, "score", score)
    monkeypatch.setattr(
        lm.cache_hook, "add_partial", lambda _kind, key, value: commits.append(key)
    )
    requests = [((str(i), "answer"), [8, i + 10], [9]) for i in range(74)]
    assert lm._loglikelihood_tokens(requests, disable_tqdm=True) == [
        (-float(i), False) for i in range(74)
    ]
    assert calls == [64, 10, 8, 2]
    assert len(set(commits)) == len(commits) == 74
    assert lm.oom_retries == 1 and lm.reused_probe_batches == 1


@pytest.mark.gpu
@pytest.mark.parametrize("family", ["qwen3", "llama"])
@pytest.mark.parametrize("integer", [False, True])
@pytest.mark.parametrize("two_devices", [False, True])
@torch.no_grad()
def test_auto_presets_preserve_gpu_scores(family, integer, two_devices):
    from twinquant.evaluation.parallel import place_evaluation_model

    if two_devices and torch.cuda.device_count() < 2:
        pytest.skip("requires two CUDA devices")
    if integer:
        model = deployment_model(depth=2, family=family)
    else:
        cfg, cls = (
            (Qwen3Config, Qwen3ForCausalLM)
            if family == "qwen3"
            else (LlamaConfig, LlamaForCausalLM)
        )
        model = (
            cls(
                cfg(
                    vocab_size=128,
                    hidden_size=64,
                    intermediate_size=128,
                    num_hidden_layers=2,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    head_dim=32,
                )
            )
            .eval()
            .requires_grad_(False)
        )
    model.cuda()
    model.config.use_cache = False
    if two_devices:
        place_evaluation_model(model, ("cuda:0", "cuda:1"))
    args = dict(pretrained=model, tokenizer=tokenizer(), device="cuda:0", max_length=32)
    requests = [(None, [i + 8] * (9 + i % 4), [9, 10]) for i in range(70)]
    with torch.no_grad():
        expected = BatchedLM(**args, batch_size=1)._loglikelihood_tokens(
            requests, disable_tqdm=True
        )
        for mode in ("reference", "streamed"):
            lm = BatchedLM(**args, batch_size="auto", scoring=mode)
            actual = lm._loglikelihood_tokens(requests, disable_tqdm=True)
            torch.testing.assert_close(
                torch.tensor(actual),
                torch.tensor(expected),
                atol=0 if integer else 1e-4,
                rtol=0,
            )
            assert [a["batch"] for a in lm.search.attempts] == [64]
            assert lm.reused_probe_batches == 1 and lm.scored_requests == 70


@pytest.mark.gpu
@pytest.mark.parametrize("family", ["qwen3", "llama"])
@pytest.mark.parametrize("batch", [3, 65])
@torch.no_grad()
def test_batched_decoder_graph(family, batch):
    from twinquant.evaluation.graph import ExactGraph

    model = deployment_model(depth=1, family=family).cuda()
    lm = BatchedLM(
        pretrained=model,
        tokenizer=tokenizer(),
        device="cuda:0",
        max_length=32,
        batch_size=batch,
        scoring="streamed",
    )
    with torch.no_grad():
        graph = ExactGraph(model, lm.decode, min_calls=1, headroom_bytes=0)
        ids = torch.arange(8, 25, device="cuda")[None].repeat(batch, 1)
        assert torch.equal(graph(ids), lm.decode(ids))
        assert torch.equal(graph(ids + 1), lm.decode(ids + 1))
        assert graph.stats().get("replays", 0) == 1, graph.stats()
        graph.clear()


@pytest.mark.gpu
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA devices")
@pytest.mark.parametrize("family", ["qwen3", "llama"])
@torch.no_grad()
def test_streamed_scoring_with_generic_two_device_placement(family):
    from twinquant.evaluation.parallel import place_evaluation_model

    cfg, cls = (
        (Qwen3Config, Qwen3ForCausalLM)
        if family == "qwen3"
        else (LlamaConfig, LlamaForCausalLM)
    )
    model = (
        cls(
            cfg(
                vocab_size=128,
                hidden_size=64,
                intermediate_size=128,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=32,
                tie_word_embeddings=True,
            )
        )
        .eval()
        .requires_grad_(False)
        .cuda()
    )
    model.config.use_cache = False
    args = dict(
        pretrained=model,
        tokenizer=tokenizer(),
        device="cuda:0",
        max_length=32,
        batch_size=3,
    )
    requests = [(None, [8, 9], [10, 11]), (None, [8, 9, 10], [12]), (None, [8], [10])]
    expected = BatchedLM(**args, scoring="streamed")._loglikelihood_tokens(
        requests, disable_tqdm=True
    )
    place_evaluation_model(model, ("cuda:0", "cuda:1"))
    for mode in ("reference", "streamed"):
        lm = BatchedLM(**args, scoring=mode)
        actual = lm._loglikelihood_tokens(requests, disable_tqdm=True)
        torch.testing.assert_close(
            torch.tensor(actual), torch.tensor(expected), atol=1e-5, rtol=0
        )
    assert model.model.embed_tokens.weight.device.index == 0
    assert model.lm_head.weight.device.index == 1
