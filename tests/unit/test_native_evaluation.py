"""Native integer evaluation routing and floating reduction safeguards."""

from types import SimpleNamespace

import pytest
import torch

from twinquant.evaluation.numerics import SequenceLinears


class IntegerProjection(torch.nn.Module):
    integer_backend = True

    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, inputs):
        self.calls.append(tuple(inputs.shape))
        return inputs + 1


class FixtureRMSNorm(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, inputs):
        self.calls.append(tuple(inputs.shape))
        return inputs


def test_native_projection_flattens_batch_but_norm_remains_sequence_local():
    model = torch.nn.Sequential(IntegerProjection(), FixtureRMSNorm())
    protection = SequenceLinears(model)
    assert protection.quantized and protection.native_integer
    values = torch.randn(3, 7, 32)
    with protection.bind([7, 5, 3]):
        actual = model(values)
    assert model[0].calls == [(3, 7, 32)]
    assert model[1].calls == [(1, 7, 32), (1, 5, 32), (1, 3, 32)]
    assert all("forward" not in module.__dict__ for module in model)
    for index, length in enumerate((7, 5, 3)):
        assert torch.equal(actual[index, :length], values[index, :length] + 1)


def test_deployment_loading_never_reads_training_weights(tmp_path, monkeypatch):
    from tests.helpers import deployment_model, tokenizer
    from twinquant.inference.artifacts import save_inference, load_inference
    from twinquant.training.artifacts import prepared

    save_inference(deployment_model(), tokenizer(), tmp_path)
    monkeypatch.setattr(
        prepared, "load_prepared", lambda *args: pytest.fail("Training weights loaded")
    )
    model = load_inference(tmp_path)
    assert all("twinquant.training" not in type(m).__module__ for m in model.modules())
    assert any(getattr(m, "integer_backend", False) for m in model.modules())


def test_public_integer_entrypoint_accepts_arbitrary_batches():
    from twinquant.evaluation.cli import eval_parser

    for batch in ("7", "3", "auto"):
        args = eval_parser().parse_args(
            [
                "--model-path",
                "/model",
                "--output-path",
                "/tmp/out.json",
                "--model-type",
                "int4",
                "--batch-size",
                batch,
            ]
        )
        assert args.model_type == "int4" and str(args.batch_size) == batch


def test_parallel_uses_standalone_weight_estimate(monkeypatch, tmp_path):
    from twinquant.evaluation.config import EvalConfig
    from twinquant.evaluation.parallel import choose_parallel
    from twinquant.inference import artifacts as inference

    calls = []
    monkeypatch.setattr(
        inference, "estimate_nbytes", lambda value: calls.append(value) or 30 * 1024**3
    )
    monkeypatch.setattr(
        torch.cuda, "mem_get_info", lambda device: (140 * 1024**3, 140 * 1024**3)
    )
    monkeypatch.setattr(
        "twinquant.evaluation.batching.headroom", lambda device: 8 * 1024**3
    )
    config = EvalConfig(model_path=tmp_path, model_type="int4", gpus="0,1")
    assert choose_parallel(config) == "data" and calls == [tmp_path]
    monkeypatch.setattr(
        torch.cuda, "mem_get_info", lambda device: (40 * 1024**3, 140 * 1024**3)
    )
    assert choose_parallel(config) == "layer"


def test_graph_planning_counts_actual_batches_and_reused_probe(monkeypatch):
    from tests.helpers import native_model
    from tests.helpers import tokenizer
    from twinquant.evaluation.scoring import BatchedLM

    model = native_model()
    lm = BatchedLM(
        pretrained=model,
        tokenizer=tokenizer(),
        device="cpu",
        max_length=32,
        batch_size="auto",
        scoring="streamed",
    )
    graph = SimpleNamespace(planned_shapes=None)
    lm.graph = graph
    groups_seen = []

    def score(groups):
        shape = ((len(groups), len(groups[0][0])), lm._graph_key(groups))
        groups_seen.append(graph.planned_shapes[shape])
        return [(-float(index), False) for _, members in groups for index, _ in members]

    def find(_score, groups):
        # A successful capacity probe has already scored the first full batch.
        lm.search.result = (
            3,
            [
                (-float(index), False)
                for _, members in groups[:3]
                for index, _ in members
            ],
        )
        return 3

    monkeypatch.setattr(lm, "score", score)
    monkeypatch.setattr(lm.search, "find", find)
    requests = [((str(index), "answer"), [8, index + 10], [9]) for index in range(39)]
    answers = lm._loglikelihood_tokens(requests, disable_tqdm=True)
    assert answers == [(-float(index), False) for index in range(39)]
    assert groups_seen == list(range(12, 0, -1))
    assert lm.reused_probe_batches == 1 and graph.planned_shapes is None


@pytest.mark.gpu
@pytest.mark.parametrize("family", ["qwen3", "llama"])
@pytest.mark.parametrize("scoring", ["reference", "streamed"])
@torch.no_grad()
def test_native_session_graph_keeps_ragged_batches_and_new_tokens_exact(
    family, scoring
):
    from tests.helpers import deployment_model
    from tests.helpers import tokenizer
    from twinquant.evaluation.session import EvaluationSession

    model = deployment_model(depth=1, family=family).cuda().eval()
    model.config.use_cache = False
    args = SimpleNamespace(
        batch_size=3,
        max_length=64,
        scoring=scoring,
        device="cuda:0",
        dtype="bfloat16",
        trust_remote_code=False,
        backend="int4_cuda",
    )

    def groups(offset, lengths=(17, 13, 17)):
        return [
            (
                list(range(8 + offset, 8 + offset + length)),
                [(index, (None, [8], [9, 10]))],
            )
            for index, length in enumerate(lengths)
        ]

    with EvaluationSession() as session:
        lm = session.get_lm(args, model, tokenizer())
        graph = session.graph
        assert (
            graph is lm.graph
            and graph.max_graphs == 4
            and graph.max_bytes == 8 * 1024**3
        )
        graph.min_calls, graph.headroom_bytes = 1, 0
        lm.graph = None
        expected = {offset: lm.score(groups(offset)) for offset in (0, 1)}
        for offset in (0, 1):
            assert lm.score(groups(offset)) == [
                lm.score([group])[0] for group in groups(offset)
            ]
        changed_lengths = lm.score(groups(1, (17, 9, 17)))
        lm.graph = graph
        assert lm.score(groups(0)) == expected[0]
        assert lm.score(groups(1)) == expected[1]
        assert graph.stats().get("replays", 0) == 1, graph.stats()
        assert lm.score(groups(1, (17, 9, 17))) == changed_lengths
        assert graph.stats()["cached_shapes"] == 2
        next(
            m for m in model.modules() if getattr(m, "integer_backend", False)
        ).e_scales.mul_(1.01)
        lm.graph = None
        mutated = lm.score(groups(0))
        lm.graph = graph
        assert lm.score(groups(0)) == mutated
        assert graph.stats()["invalidations"] == 1
