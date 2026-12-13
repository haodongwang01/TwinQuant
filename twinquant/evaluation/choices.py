"""Label-independent stability checks for close multiple-choice scores."""

from collections import defaultdict

import torch


def close_choices(requests, answers, tasks, dtype):
    """Select whole documents within a margin scaled by scoring precision.

    Use the task's own choice lengths and reported normalization. Labels and
    correctness are never consulted. This is a numerical guard, not a proof of
    equivalence; fixed, held-out and full evaluation gates remain mandatory.
    """
    epsilon = torch.finfo(dtype).eps
    documents = defaultdict(list)
    for index, request in enumerate(requests):
        task = tasks.get(getattr(request, "task_name", None))
        if task is not None and task.OUTPUT_TYPE == "multiple_choice":
            documents[(request.task_name, request.doc_id)].append(index)
    selected = []
    for (name, _), indices in documents.items():
        if len(indices) < 2:
            continue
        task = tasks[name]
        choices = task.doc_to_choice(requests[indices[0]].doc)
        if len(choices) != len(indices):
            continue
        metrics = task.aggregation()
        for metric in ("acc", "acc_norm", "acc_bytes"):
            if metric not in metrics:
                continue
            scores = []
            for index in indices:
                choice = choices[requests[index].idx]
                divisor = (len(choice) if metric == "acc_norm" else
                           len(choice.encode("utf-8")) if metric == "acc_bytes" else 1)
                scores.append(answers[index][0] / max(1, divisor))
            first, second = sorted(scores, reverse=True)[:2]
            if first - second <= 4 * epsilon * max(1, abs(first), abs(second)):
                selected.extend(indices)
                break
    return sorted(selected)
