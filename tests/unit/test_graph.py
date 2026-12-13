import pytest
import torch
from twinquant.evaluation.graph import ExactGraph


def small(device):
    return (
        torch.nn.Sequential(torch.nn.Embedding(32, 8), torch.nn.Linear(8, 16))
        .to(device)
        .eval()
        .requires_grad_(False)
    )


def test_cpu_fallback_and_no_gradients_are_silently_removed():
    model = small("cpu")
    ids = torch.tensor([[1, 2, 3]])
    runner = ExactGraph(model, model)
    with torch.no_grad():
        assert torch.equal(runner(ids), model(ids))
    assert runner.stats()["unsupported_calls"] == 1
    model.train().requires_grad_(True)
    runner(ids).sum().backward()
    assert model[0].weight.grad is not None


def test_public_integer_backend_accepts_arbitrary_batches():
    from twinquant.evaluation.cli import eval_parser

    base = [
        "--model-path",
        "/qwen",
        "--tasks",
        "hellaswag",
        "--model-type",
        "int4",
        "--output-path",
        "/tmp/eval.json",
    ]
    for batch in ("1", "3", "auto"):
        assert (
            str(eval_parser().parse_args(base + ["--batch-size", batch]).batch_size)
            == batch
        )


def test_pool_accounting_uses_only_safe_global_snapshot(monkeypatch):
    from types import SimpleNamespace
    from twinquant.evaluation.graph import graph_pool_nbytes

    def snapshot():
        return [
            dict(device=0, segment_pool_id=(7, 0), total_size=11),
            dict(device=0, segment_pool_id=(7, 0), total_size=13),
            dict(device=1, segment_pool_id=(7, 0), total_size=17),
            dict(device=0, segment_pool_id=(9, 0), total_size=19),
        ]

    monkeypatch.setattr(torch.cuda, "memory_snapshot", snapshot)
    assert graph_pool_nbytes(SimpleNamespace(pool=lambda: (7, 0)), "cuda:0") == 24


@pytest.mark.gpu
@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA graph validation requires a GPU"
)
@torch.no_grad()
def test_replay_new_inputs_keeps_previous_output_and_invalidates_weights():
    model = small("cuda")
    runner = ExactGraph(model, model, min_calls=1, headroom_bytes=0)
    a, b = (
        torch.tensor([[1, 2, 3]], device="cuda"),
        torch.tensor([[4, 5, 6]], device="cuda"),
    )
    runner(a)
    first = runner(a)
    snapshot = first.clone()
    assert torch.equal(runner(b), model(b))
    assert torch.equal(first, snapshot)
    assert runner.stats()["replays"] == 2
    assert 0 < runner.stats()["cache_bytes"] <= runner.max_bytes
    model[1].weight.add_(0.01)
    assert torch.equal(runner(b), model(b))
    assert runner.stats()["invalidations"] == 1
    runner.clear()
    assert not runner.graphs


@pytest.mark.gpu
@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA graph validation requires a GPU"
)
@torch.no_grad()
def test_lru_and_numerical_rejection_fall_back_without_retrying():
    model = small("cuda")
    runner = ExactGraph(model, model, min_calls=1, max_graphs=1, headroom_bytes=0)
    for n in (4, 5):
        ids = torch.ones((1, n), dtype=torch.long, device="cuda")
        assert torch.equal(runner(ids), model(ids))
    assert len(runner.graphs) == 1 and runner.stats()["evictions"] == 1
    runner.clear()

    def changed_in_capture(ids):
        return model(ids) + int(torch.cuda.is_current_stream_capturing())

    bad = ExactGraph(model, changed_in_capture, min_calls=1, headroom_bytes=0)
    for _ in range(3):
        assert torch.equal(bad(ids), model(ids))
    assert not bad.graphs and bad.stats()["capture_failures"] == 1
    assert "differ" in next(iter(bad.rejected.values()))
    limited = ExactGraph(model, model, min_calls=1, max_bytes=1, headroom_bytes=0)
    assert torch.equal(limited(ids), model(ids))
    assert not limited.graphs and limited.stats()["capture_failures"] == 1


@pytest.mark.gpu
@torch.no_grad()
def test_rare_shapes_skip_scans_but_replay_still_checks_mutations(monkeypatch):
    model = small("cuda")
    runner = ExactGraph(model, model, min_calls=3, headroom_bytes=0)
    original, scans = runner._state, []

    def state():
        scans.append(1)
        return original()

    monkeypatch.setattr(runner, "_state", state)
    ids = torch.tensor([[1, 2, 3]], device="cuda")
    for _ in range(2):
        assert torch.equal(runner(ids), model(ids))
    assert not scans
    runner(ids)
    assert runner.stats()["captures"] == 1
    scans.clear()
    model[1].weight.add_(0.1)
    assert torch.equal(runner(ids[:, :2]), model(ids[:, :2]))
    assert not scans
    assert torch.equal(runner(ids), model(ids))
    assert scans and runner.stats()["invalidations"] == 1
    runner.clear()


@pytest.mark.gpu
@torch.no_grad()
def test_integer_graph_invalidates_frozen_rotation_mutations():
    from tests.helpers import deployment_model

    model = deployment_model().cuda()

    def call(ids):
        return model(ids, use_cache=False).logits

    runner = ExactGraph(model, call, min_calls=1, headroom_bytes=0)
    ids = torch.arange(8, 25, device="cuda")[None]
    assert torch.equal(runner(ids), call(ids))
    assert torch.equal(runner(ids + 1), call(ids + 1))
    assert runner.stats().get("replays", 0) == 1
    model.R1.weight.add_(0.001)
    assert torch.equal(runner(ids), call(ids))
    assert runner.stats()["invalidations"] == 1
    runner.clear()


@pytest.mark.gpu
@torch.no_grad()
def test_graph_keys_separate_ragged_semantics_and_survive_stream_switch():
    model = small("cuda")
    runner = ExactGraph(model, model, min_calls=1, max_graphs=2, headroom_bytes=0)
    ids = torch.tensor([[1, 2, 3], [4, 5, 6]], device="cuda")
    runner(ids, graph_key=(3, 2))
    first = runner(ids, graph_key=(3, 2))
    other = torch.cuda.Stream()
    other.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(other):
        second = runner(ids + 1, graph_key=(3, 2))
    torch.cuda.current_stream().wait_stream(other)
    assert torch.equal(first, model(ids))
    assert torch.equal(second, model(ids + 1))
    runner(ids, graph_key=(3, 1))
    assert runner.stats()["cached_shapes"] == 2
    # Budget eviction must keep previous independently owned results valid.
    runner(ids, graph_key=(3, 3))
    runner.clear()
    assert torch.equal(first, model(ids))
    assert torch.equal(second, model(ids + 1))


@pytest.mark.gpu
@pytest.mark.parametrize("phase", ["warmup", "capture"])
@torch.no_grad()
def test_partial_capture_failure_releases_queued_buffers_and_retries_eager(phase):
    model = small("cuda")
    caller = torch.cuda.current_stream()

    def call(ids):
        output = model(ids)
        capturing = torch.cuda.is_current_stream_capturing()
        if (phase == "capture" and capturing) or (
            phase == "warmup"
            and not capturing
            and torch.cuda.current_stream() != caller
        ):
            raise ValueError("Injected partial capture failure")
        return output

    runner = ExactGraph(model, call, min_calls=1, headroom_bytes=0)
    ids = torch.tensor([[1, 2, 3]], device="cuda")
    assert torch.equal(runner(ids), model(ids))
    assert torch.equal(runner(ids + 1), model(ids + 1))
    assert runner.stats()["capture_failures"] == 1 and not runner.graphs
    runner.clear()
