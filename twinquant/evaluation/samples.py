"""Official per-document measurement normalization and aggregation checks."""

from __future__ import annotations
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

PROXY_SHARD_COUNT = 4

PROXY_TASKS = tuple(
    f"twinquant_wikitext_train_holdout_{index}" for index in range(PROXY_SHARD_COUNT)
)


def _page_value(row: Mapping[str, Any]) -> str:
    if "page" in row:
        value = row["page"]
    elif "text" in row:
        value = row["text"]
    else:
        raise KeyError("WikiText document row has neither 'page' nor 'text'")
    if not isinstance(value, str):
        raise TypeError("WikiText document page must be a string")
    return value


def document_sha256(page: str) -> str:
    if not isinstance(page, str):
        raise TypeError("page must be a string")
    return hashlib.sha256(page.encode("utf-8")).hexdigest()


def document_instance_sha256(
    page_sha256: str,
    occurrence_index: int,
    occurrence_count: int,
) -> str:
    """Return a stable unique identity for one occurrence of a page payload."""

    occurrence_index = int(occurrence_index)
    occurrence_count = int(occurrence_count)
    if occurrence_count <= 0 or not 0 <= occurrence_index < occurrence_count:
        raise ValueError("Invalid document occurrence metadata")
    try:
        page_hash_bytes = bytes.fromhex(str(page_sha256))
    except ValueError as error:
        raise ValueError("page_sha256 must be hexadecimal") from error
    if len(page_hash_bytes) != 32:
        raise ValueError("page_sha256 must contain 32 bytes")
    if occurrence_count == 1:
        return str(page_sha256)
    payload = (
        b"G32R6-document-instance-v1\0"
        + page_hash_bytes
        + occurrence_index.to_bytes(8, byteorder="big", signed=False)
        + occurrence_count.to_bytes(8, byteorder="big", signed=False)
    )
    return hashlib.sha256(payload).hexdigest()


def _word_metric(sample: Mapping[str, Any]) -> Tuple[float, int]:
    candidates = [
        sample.get("word_perplexity"),
        (
            dict(sample.get("metrics", {})).get("word_perplexity")
            if isinstance(sample.get("metrics"), Mapping)
            else None
        ),
    ]
    for value in candidates:
        if isinstance(value, (tuple, list)) and len(value) == 2:
            loglikelihood = float(value[0])
            word_count = int(value[1])
            if math.isfinite(loglikelihood) and word_count > 0:
                return loglikelihood, word_count
    raise ValueError("Logged lm-eval sample has no valid word_perplexity pair")


def normalize_lm_eval_samples(results: Mapping[str, Any]) -> List[Dict[str, Any]]:
    samples_by_task = results.get("samples")
    if not isinstance(samples_by_task, Mapping):
        raise ValueError("lm-eval results contain no logged samples")
    normalized: List[Dict[str, Any]] = []
    seen: set[Tuple[str, str]] = set()
    for task in sorted(samples_by_task):
        samples = samples_by_task[task]
        if not isinstance(samples, Sequence) or isinstance(samples, (str, bytes)):
            raise TypeError(f"lm-eval samples for {task} are not a sequence")
        for sample in samples:
            if not isinstance(sample, Mapping):
                raise TypeError("lm-eval sample must be a mapping")
            doc = sample.get("doc", {})
            if not isinstance(doc, Mapping):
                raise TypeError("lm-eval logged doc must be a mapping")
            page = _page_value(doc)
            page_sha256 = document_sha256(page)
            logged_page_sha256 = str(doc.get("page_sha256") or page_sha256)
            if logged_page_sha256 != page_sha256:
                raise ValueError("Logged lm-eval page_sha256 does not match page payload")
            occurrence_index = int(doc.get("occurrence_index", 0))
            occurrence_count = int(doc.get("occurrence_count", 1))
            expected_doc_hash = document_instance_sha256(
                page_sha256,
                occurrence_index,
                occurrence_count,
            )
            doc_hash = str(doc.get("doc_hash") or expected_doc_hash)
            if doc_hash != expected_doc_hash:
                raise ValueError("Logged lm-eval doc_hash does not match document instance")
            loglikelihood, word_count = _word_metric(sample)
            key = (str(task), doc_hash)
            if key in seen:
                raise ValueError(f"Duplicate logged document sample: {key}")
            seen.add(key)
            shard_index = PROXY_TASKS.index(str(task)) if str(task) in PROXY_TASKS else None
            normalized.append(
                {
                    "task": str(task),
                    "shard_index": shard_index,
                    "doc_hash": doc_hash,
                    "page_sha256": page_sha256,
                    "occurrence_index": occurrence_index,
                    "occurrence_count": occurrence_count,
                    "loglikelihood": loglikelihood,
                    "word_count": word_count,
                }
            )
    return normalized


def word_perplexity_from_samples(samples: Sequence[Mapping[str, Any]]) -> float:
    if not samples:
        raise ValueError("Cannot aggregate an empty document sample set")
    total_loglikelihood = sum(float(sample["loglikelihood"]) for sample in samples)
    total_words = sum(int(sample["word_count"]) for sample in samples)
    if total_words <= 0 or not math.isfinite(total_loglikelihood):
        raise ValueError("Invalid logged sample totals")
    return math.exp(-total_loglikelihood / total_words)


def aggregate_document_samples(samples: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    by_task: Dict[str, List[Mapping[str, Any]]] = {}
    for sample in samples:
        by_task.setdefault(str(sample["task"]), []).append(sample)
    task_ppl = {
        task: word_perplexity_from_samples(records) for task, records in sorted(by_task.items())
    }
    return {
        "document_count": len(samples),
        "word_count": sum(int(sample["word_count"]) for sample in samples),
        "loglikelihood": sum(float(sample["loglikelihood"]) for sample in samples),
        "proxy_word_perplexity": word_perplexity_from_samples(samples),
        "shard_word_perplexity": task_ppl,
    }


def _result_task_ppl(results: Mapping[str, Any], task: str) -> float:
    task_result = dict(dict(results.get("results", {})).get(str(task), {}))
    for key in ("word_perplexity,none", "word_perplexity"):
        if key in task_result:
            value = float(task_result[key])
            if math.isfinite(value):
                return value
    raise KeyError(f"lm-eval result has no word perplexity for {task}")


def validate_logged_sample_aggregation(
    results: Mapping[str, Any],
    samples: Sequence[Mapping[str, Any]],
    *,
    relative_tolerance: float = 1.0e-10,
) -> Dict[str, Any]:
    by_task: Dict[str, List[Mapping[str, Any]]] = {}
    for sample in samples:
        by_task.setdefault(str(sample["task"]), []).append(sample)
    checks: Dict[str, Any] = {}
    for task, records in sorted(by_task.items()):
        recomputed = word_perplexity_from_samples(records)
        harness = _result_task_ppl(results, task)
        relative_error = abs(recomputed - harness) / max(abs(harness), 1.0e-24)
        if relative_error > float(relative_tolerance):
            raise ValueError(
                f"Logged samples disagree with lm-eval aggregate for {task}: "
                f"recomputed={recomputed}, harness={harness}"
            )
        checks[task] = {
            "document_count": len(records),
            "recomputed_word_perplexity": recomputed,
            "lm_eval_word_perplexity": harness,
            "relative_error": relative_error,
            "passed": True,
        }
    return {
        "passed": True,
        "relative_tolerance": float(relative_tolerance),
        "tasks": checks,
        **aggregate_document_samples(samples),
    }


def write_document_samples(path: str | Path, samples: Sequence[Mapping[str, Any]]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent)
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            for sample in samples:
                handle.write(json.dumps(dict(sample), sort_keys=True, ensure_ascii=False))
                handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
    except Exception:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise
    return target
