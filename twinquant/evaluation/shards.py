"""Exact document sharding and task-native aggregation for zero-shot evaluation."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import time
from pathlib import Path

from twinquant.evaluation.tasks import TASK_DIRECTORIES
from twinquant.artifacts.io import atomic_json
from twinquant.evaluation.config import parse_sample_shard as parse_shard

IDENTITY_KEYS = (
    "model_path",
    "model_type",
    "artifact_identity",
    "dtype",
    "batch_size",
    "max_length",
    "num_fewshot",
    "limit",
    "scoring_backend",
    "preserve_sequence_gemm",
    "preserve_sequence_norm",
    "preserve_sequence_attention",
    "batch_search_policy",
    "batch_candidates",
    "native_choice_guard",
    "use_cache",
    "apply_chat_template",
    "tokenizer_path",
    "tokenizer_class",
    "tokenizer_identity",
    "software_versions",
    "random_seeds",
    "eval_backend",
    "kernel_backend",
    "native_weight_identity",
    "deployment",
    "numeric_contract",
    "native_integer_gemm",
    "deterministic_algorithms",
    "allow_tf32",
)


def _stable_config(value):
    """Ignore process-local function addresses in lm-eval task metadata."""
    if isinstance(value, dict):
        return {key: _stable_config(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_stable_config(item) for item in value]
    if isinstance(value, str):
        return re.sub(r"^<function (.+) at 0x[0-9a-fA-F]+>$", r"<function \1>", value)
    return value


def shard_samples(task, name, value):
    if name not in TASK_DIRECTORIES:
        raise ValueError("Document sharding requires a registered zero-shot task")
    index, count = parse_shard(value)
    total = len(task.eval_docs)
    ids = list(range(index, total, count))
    if not ids:
        raise ValueError("Empty document shard")
    return {name: ids}, {
        "index": index,
        "count": count,
        "original_count": total,
        "doc_ids": ids,
        "merged": False,
    }


def document_hash(doc):
    from lm_eval.utils import handle_non_serializable, hash_string

    return hash_string(
        json.dumps(doc, indent=2, default=handle_non_serializable, ensure_ascii=False)
    )


class TaskAuditor:
    """One task manager and one immutable document-hash list per CPU auditor."""

    def __init__(self):
        self.manager = None
        self.tasks, self.hashes = {}, {}

    def task(self, name):
        from lm_eval.tasks import get_task_dict
        from twinquant.evaluation.tasks import TASK_DIRECTORIES, task_manager

        if self.manager is None:
            self.manager = task_manager(tuple(TASK_DIRECTORIES))
        if name not in self.tasks:
            self.tasks[name] = get_task_dict([name], task_manager=self.manager)[name]
        return self.tasks[name]

    def document_hashes(self, name):
        if name not in self.hashes:
            self.hashes[name] = tuple(
                document_hash(doc) for doc in self.task(name).eval_docs
            )
        return self.hashes[name]


def aggregate_samples(task, records):
    """Use the task's functions: LAMBADA perplexity is exp(-mean(loglik))."""
    if not records or len({(r["doc_id"], r["filter"]) for r in records}) != len(
        records
    ):
        raise ValueError("Missing or duplicate document metrics")
    aggregations = task.aggregation()
    keys = {(metric, r["filter"]) for r in records for metric in r["metrics"]}
    scores = {}
    for metric, filter_name in sorted(keys):
        subset = [r for r in records if r["filter"] == filter_name]
        if any(metric not in r or metric not in r["metrics"] for r in subset):
            raise ValueError("Inconsistent per-document metrics")
        value = float(aggregations[metric]([r[metric] for r in subset]))
        if not math.isfinite(value):
            raise ValueError("Non-finite aggregated metric")
        scores[f"{metric},{filter_name}"] = value
    return scores


def validate_shard(result, meta, task, name, *, document_hashes=None):
    shard = meta.get("sample_shard")
    if not shard or shard.get("merged"):
        raise ValueError("Expected an unmerged shard")
    samples, expected = shard_samples(task, name, f"{shard['index']}/{shard['count']}")
    if (
        shard != expected
        or set(result["results"]) != {name}
        or meta["tasks"] != name
        or meta["limit"] is not None
    ):
        raise ValueError("Shard identity or task mismatch")
    records = result.get("samples", {}).get(name, [])
    ids = samples[name]
    if (
        len(records) != len(ids)
        or {r["doc_id"] for r in records} != set(ids)
        or any(r["filter"] != "none" for r in records)
    ):
        raise ValueError("Missing or duplicate shard documents")
    if result["n-samples"][name] != {
        "original": len(task.eval_docs),
        "effective": len(ids),
    }:
        raise ValueError("Shard sample counts disagree")
    for record in records:
        expected_hash = (
            document_hashes[record["doc_id"]]
            if document_hashes is not None
            else document_hash(task.eval_docs[record["doc_id"]])
        )
        if (
            record["doc_hash"] != expected_hash
            or document_hash(record["doc"]) != expected_hash
        ):
            raise ValueError("Shard document hash mismatch")
        if not record.get("prompt_hash") or not record.get("target_hash"):
            raise ValueError("Missing prompt/target hashes")
    scores = aggregate_samples(task, records)
    for metric, value in scores.items():
        if not math.isclose(
            result["results"][name][metric], value, rel_tol=1e-10, abs_tol=1e-12
        ):
            raise ValueError("Shard sample aggregation mismatch")
    return records


def merge_payloads(payloads, task, name, *, document_hashes=None):
    if not payloads:
        raise ValueError("No shards to merge")
    first, first_meta = payloads[0]
    count = first_meta["sample_shard"]["count"]
    if len(payloads) != count or {
        m["sample_shard"]["index"] for _, m in payloads
    } != set(range(count)):
        raise ValueError("Missing or duplicate shard indices")
    records = []
    for result, meta in payloads:
        if meta["sample_shard"]["count"] != count:
            raise ValueError("Shard count changed")
        if any(meta.get(k) != first_meta.get(k) for k in IDENTITY_KEYS):
            raise ValueError("Shard model/evaluation identity mismatch")
        for key in ("versions", "configs"):
            if _stable_config(result[key]) != _stable_config(first[key]):
                raise ValueError("Shard task config or version mismatch")
        records.extend(
            validate_shard(result, meta, task, name, document_hashes=document_hashes)
        )
    if len(records) != len(task.eval_docs) or {r["doc_id"] for r in records} != set(
        range(len(task.eval_docs))
    ):
        raise ValueError("Incomplete full-task document coverage")
    records.sort(key=lambda r: r["doc_id"])
    merged = copy.deepcopy(first)
    scores = aggregate_samples(task, records)
    merged["results"][name] = {
        **{k: v for k, v in first["results"][name].items() if "," not in k},
        **scores,
    }
    # Standard errors are never averaged across shards. Reconstruct analytic
    # mean stderr; bootstrap-only stderr is explicitly unavailable.
    from lm_eval.api.metrics import mean, mean_stderr

    for metric, aggregation in task.aggregation().items():
        if f"{metric},none" not in scores:
            continue
        stderr = mean_stderr if aggregation is mean else None
        merged["results"][name][f"{metric}_stderr,none"] = (
            float(stderr([r[metric] for r in records])) if stderr else "N/A"
        )
    merged["n-samples"][name] = {"original": len(records), "effective": len(records)}
    if "sample_len" in merged["results"][name]:
        merged["results"][name]["sample_len"] = len(records)
    merged["samples"] = {name: records}
    meta = copy.deepcopy(first_meta)
    meta["workers"] = [
        {
            "device": m.get("device"),
            "timing": m.get("timing", {}),
            "batching": m.get("batching", {}),
        }
        for _, m in payloads
    ]
    meta["timing"] = {"aggregation": "maximum_per_worker_not_parent_wall_time"}
    for key in (
        "loading_seconds",
        "total_seconds",
        "evaluation_seconds",
        "serialization_seconds",
    ):
        meta["timing"][key] = max(
            m.get("timing", {}).get(key, 0.0) for _, m in payloads
        )
    meta.pop("batching", None)
    meta["sample_shard"] = {
        "merged": True,
        "count": count,
        "indices": list(range(count)),
        "coverage": len(records),
        "aggregation": "original_task_functions",
    }
    return merged, meta


def merge_shards(paths, output, task_name, *, auditor=None):
    started = time.perf_counter()
    paths, output = list(map(Path, paths)), Path(output)
    auditor = auditor or TaskAuditor()
    task, hashes = auditor.task(task_name), auditor.document_hashes(task_name)
    raw = [(p.read_bytes(), p.with_suffix(".meta.json").read_bytes()) for p in paths]
    sources = [
        {
            "path": str(p),
            "sha256": hashlib.sha256(r).hexdigest(),
            "metadata_sha256": hashlib.sha256(m).hexdigest(),
        }
        for p, (r, m) in zip(paths, raw)
    ]
    hashes_digest = hashlib.sha256(json.dumps(hashes).encode()).hexdigest()
    meta_path = output.with_suffix(".meta.json")
    if output.exists() and meta_path.exists():
        old_meta, old_raw = json.loads(meta_path.read_text()), output.read_bytes()
        if (
            old_meta.get("sample_shard", {}).get("sources") == sources
            and old_meta.get("document_hashes_sha256") == hashes_digest
            and old_meta.get("merged_result_sha256")
            == hashlib.sha256(old_raw).hexdigest()
        ):
            result = json.loads(old_raw)
            require_full_coverage(result, old_meta, {task_name})
            return result
    payloads = [(json.loads(r), json.loads(m)) for r, m in raw]
    result, meta = merge_payloads(payloads, task, task_name, document_hashes=hashes)
    samples_path = output.with_suffix(".samples.jsonl")
    samples_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = samples_path.with_suffix(".jsonl.tmp")
    records = result["samples"][task_name]
    if task_name == "wikitext":
        from twinquant.evaluation.samples import normalize_lm_eval_samples

        records = normalize_lm_eval_samples(result)
    temporary.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
    )
    temporary.replace(samples_path)
    meta.update(
        output_path=str(output),
        document_samples={
            "enabled": True,
            "format": "normalized" if task_name == "wikitext" else "raw_lm_eval",
            "path": str(samples_path),
        },
    )
    meta["sample_shard"]["sources"] = sources
    meta["document_hashes_sha256"] = hashes_digest
    meta["merge_seconds"] = time.perf_counter() - started
    atomic_json(output, result)
    meta["merged_result_sha256"] = hashlib.sha256(output.read_bytes()).hexdigest()
    atomic_json(output.with_suffix(".meta.json"), meta)
    return result


def require_full_coverage(result, meta, tasks):
    """Full-result auditors reject individual or incompletely merged shards."""
    if "task_metadata" in meta:
        if set(meta["task_metadata"]) != set(tasks):
            raise ValueError("Combined task provenance is incomplete")
        for name in tasks:
            require_full_coverage(result, meta["task_metadata"][name], {name})
        return
    shard = meta.get("sample_shard")
    if not shard:
        return
    if not shard.get("merged"):
        raise ValueError("An unmerged shard is not a full official result")
    count = shard.get("count", 0)
    if (
        count < 1
        or shard.get("indices") != list(range(count))
        or len(tasks) != 1
        or shard.get("aggregation") != "original_task_functions"
    ):
        raise ValueError("Incomplete shard merge provenance")
    name = next(iter(tasks))
    total = result["n-samples"][name]["original"]
    records = result.get("samples", {}).get(name, [])
    if (
        shard.get("coverage") != total
        or len(records) != total
        or {r["doc_id"] for r in records} != set(range(total))
        or any(r.get("filter") != "none" for r in records)
    ):
        raise ValueError("Incomplete or duplicate merged document coverage")
