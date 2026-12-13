"""One model and task manager per session, without responses leaking across tasks."""

import torch
from tests.helpers import native_model


def test_persistent_session_reuses_model_and_cleans_task_responses(monkeypatch):
    from types import SimpleNamespace
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast
    from twinquant.evaluation.session import EvaluationSession

    model = native_model()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(
            models.WordLevel({str(i): i for i in range(128)}, unk_token="0")
        ),
        unk_token="0",
        eos_token="1",
        pad_token="2",
    )
    args = SimpleNamespace(
        backend="hf",
        scoring="streamed",
        stop_requested=lambda: False,
        batch_size="1",
        max_length=64,
        device="cpu",
        dtype="bfloat16",
        trust_remote_code=False,
    )
    calls = []
    task = SimpleNamespace(_instances=["old_response"])
    import lm_eval.tasks

    monkeypatch.setattr(lm_eval.tasks, "TaskManager", lambda **kwargs: object())
    monkeypatch.setattr(
        lm_eval.tasks,
        "get_task_dict",
        lambda names, **kw: calls.append(names) or {"dummy": task},
    )
    with EvaluationSession() as session:
        session.bind(("model",), model, tokenizer)
        lm = session.get_lm(args, model, tokenizer)
        ids = torch.arange(8, 24)[None]
        expected = lm._model_call(ids)
        assert session.get_lm(args, model, tokenizer) is lm
        torch.testing.assert_close(lm._model_call(ids), expected, rtol=0, atol=0)
        session.task_objects(["dummy"])
        task._instances = ["completed_shard_response"]
        assert session.task_objects(["dummy"])["dummy"] is task
        assert task._instances is None and len(calls) == 1
    assert session.model is None and session.lm is None


def test_harness_reuses_one_task_manager_across_session_calls(monkeypatch, tmp_path):
    from types import SimpleNamespace
    import lm_eval.evaluator
    import lm_eval.tasks
    import lm_eval.utils
    from twinquant.evaluation.session import EvaluationSession
    from twinquant.evaluation.harness import _run_lm_eval

    managers, loaded, evaluated = [], [], []
    task = SimpleNamespace(_instances=None)

    def manager_factory(**kwargs):
        manager = object()
        managers.append(manager)
        return manager

    def evaluate(**kwargs):
        assert kwargs["tasks"][0]._instances is None
        kwargs["tasks"][0]._instances = ["previous shard response"]
        evaluated.append(kwargs["task_manager"])
        return {"results": {}}

    monkeypatch.setattr(lm_eval.tasks, "TaskManager", manager_factory)
    monkeypatch.setattr(
        lm_eval.tasks,
        "get_task_dict",
        lambda names, **kw: loaded.append(names) or {"dummy": task},
    )
    monkeypatch.setattr(lm_eval.evaluator, "simple_evaluate", evaluate)
    monkeypatch.setattr(lm_eval.utils, "make_table", lambda *args: "")
    args = SimpleNamespace(
        tasks="dummy",
        include_path="",
        sample_shard=None,
        sample_ids=None,
        limit=None,
        log_samples=False,
        output_path=tmp_path / "result.json",
        samples_output_path="",
        num_fewshot=0,
        batch_size=1,
        device="cpu",
    )
    with EvaluationSession() as session:
        monkeypatch.setattr(session, "get_lm", lambda *args: object())
        for _ in range(2):
            _run_lm_eval(args, torch.nn.Linear(2, 2), None, session=session)
        assert len(managers) == len(loaded) == 1
        assert evaluated == [session.manager, session.manager]
