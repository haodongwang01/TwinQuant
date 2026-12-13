"""Close-choice repair must be label-independent and preserve task scoring."""

from types import SimpleNamespace

import pytest
import torch
from lm_eval.api.instance import Instance
from lm_eval.models.huggingface import HFLM

from twinquant.evaluation.choices import close_choices
from twinquant.evaluation.scoring import BatchedLM


def task(metric="acc_norm"):
    return SimpleNamespace(OUTPUT_TYPE="multiple_choice", doc_to_choice=lambda doc: doc["choices"],
                           aggregation=lambda: {metric: None})


def requests():
    return [Instance("loglikelihood", {"choices": ["a" * 10, "b" * 20]}, ("context", " answer"),
                     choice, ("task", doc, 1)) for doc in (0, 1) for choice in (0, 1)]


def test_choice_guard_uses_benchmark_lengths_without_gold_labels():
    responses = [(-2.0, False), (-4.001, False), (-1.0, False), (-10.0, False)]
    assert close_choices(requests(), responses, {"task": task()}, torch.float16) == [0, 1]
    assert close_choices(requests(), responses, {"task": task("acc")}, torch.float16) == []


def test_choice_guard_tracks_scoring_precision():
    responses = [(-100.0, False), (-101.0, False), (-1.0, False), (-10.0, False)]
    assert close_choices(requests(), responses, {"task": task("acc")}, torch.float16) == []
    assert close_choices(requests(), responses, {"task": task("acc")}, torch.bfloat16) == [0, 1]


@pytest.mark.parametrize("fail", [False, True])
def test_only_ambiguous_choices_are_rechecked_and_execution_is_restored(monkeypatch, fail):
    lm = object.__new__(BatchedLM)
    lm._model = SimpleNamespace(dtype=torch.float16)
    lm.requested_batch, lm.scoring, lm.softmax_dtype = 7, "streamed", None
    lm.native_choice_guard, lm.choice_tasks = True, {"task": task()}
    lm.stable_requests, lm.stable_seconds = 0, 0.0
    calls = []

    def score(self, rows, disable_tqdm=False):
        calls.append((self.requested_batch, self.scoring, len(rows)))
        if self.requested_batch == 1:
            if fail:
                raise RuntimeError("Injected refinement failure")
            return [(-2.0, False), (-4.01, False)]
        return [(-2.0, False), (-4.001, False), (-1.0, False), (-10.0, False)]

    monkeypatch.setattr(HFLM, "loglikelihood", score)
    if fail:
        with pytest.raises(RuntimeError, match="refinement"):
            lm.loglikelihood(requests())
    else:
        assert lm.loglikelihood(requests()) == [(-2.0, False), (-4.01, False), (-1.0, False), (-10.0, False)]
        assert lm.stable_requests == 2
    assert calls == [(7, "streamed", 4), (1, "reference", 2)]
    assert (lm.requested_batch, lm.scoring) == (7, "streamed")
