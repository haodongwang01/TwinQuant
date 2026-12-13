"""Public evaluation loads standalone models and reuses the same session."""

import json
from types import SimpleNamespace

import pytest
import torch

from tests.helpers import deployment_model, native_model, tokenizer
from twinquant.inference.artifacts import save_inference
from twinquant.evaluation.config import EvalConfig
from twinquant.evaluation.api import evaluate
from twinquant.evaluation.session import EvaluationSession


def check_public_evaluation(family, integer, tmp_path, monkeypatch):
    import lm_eval.evaluator
    import lm_eval.utils

    source = tmp_path / "model"
    if integer:
        save_inference(deployment_model(family), tokenizer(), source)
    else:
        native_model(family).bfloat16().save_pretrained(source)
        tokenizer().save_pretrained(source)
    task = SimpleNamespace(_instances=None)
    observed = []

    def score(**kwargs):
        lm = kwargs["model"]
        answers = lm._loglikelihood_tokens(
            [(None, [8, 9], [10, 11]), (None, [8, 9, 10], [12])], disable_tqdm=True
        )
        assert all(torch.isfinite(torch.tensor(value)) for value, _ in answers)
        observed.append(answers)
        assert kwargs["num_fewshot"] == 0
        assert kwargs["bootstrap_iters"] == 0
        return {"results": {"wikitext": {"word_perplexity,none": 1.0}}, "samples": {}}

    monkeypatch.setattr(lm_eval.evaluator, "simple_evaluate", score)
    monkeypatch.setattr(lm_eval.utils, "make_table", lambda *_args: "")
    with EvaluationSession() as session:
        monkeypatch.setattr(session, "task_manager", lambda *_args, **_kwargs: None)
        monkeypatch.setattr(session, "task_objects", lambda *_args: {"wikitext": task})
        for index in range(2):
            result = evaluate(
                EvalConfig(
                    model_path=source,
                    model_type="auto",
                    tasks="wikitext",
                    device="cuda:0" if integer else "cpu",
                    max_length=32,
                    batch_size=3,
                    output_path=tmp_path / f"eval_{index}.json",
                ),
                session=session,
            )
            meta = json.loads(result.metadata_path.read_text())
            assert meta["model_type"] == ("int4" if integer else "hf")
            assert meta["native_integer_gemm"] is integer
            assert meta["timing"]["session_reused"] is bool(index)
            assert meta["use_cache"] is False and meta["apply_chat_template"] is False
            if integer:
                assert meta["deployment"]["format"] == "twinquant_inference_v1"
                assert (session.graph is None) == (family == "qwen3_moe")
        assert session.loads == 1
        assert observed[0] == observed[1]
    assert session.model is None and session.graph is None


@pytest.mark.parametrize("family", ["qwen3", "llama", "qwen3_moe"])
def test_public_hf_session(family, tmp_path, monkeypatch):
    check_public_evaluation(family, False, tmp_path, monkeypatch)


@pytest.mark.gpu
@pytest.mark.parametrize("family", ["qwen3", "llama", "qwen3_moe"])
def test_public_integer_session(family, tmp_path, monkeypatch):
    check_public_evaluation(family, True, tmp_path, monkeypatch)
