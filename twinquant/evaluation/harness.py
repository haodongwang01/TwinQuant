"""Shared PPL and zero-shot execution for HF and standalone integer models."""

import argparse
import json
import logging
import os
import time
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from typing import List, Optional
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from twinquant.data.cache import setup_hf_cache_env

logger = logging.getLogger(__name__)


def _setup_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")


def _dtype(name: str) -> torch.dtype:
    return {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[name]


def _task_list(tasks: str) -> List[str]:
    parsed = [task.strip() for task in tasks.split(",") if task.strip()]
    if not parsed:
        raise ValueError("--tasks must contain at least one task")
    return parsed


def _configure_cache(args: argparse.Namespace) -> Optional[str]:
    env_update = setup_hf_cache_env(str(args.data_cache), offline=args.offline)
    os.environ.update(env_update)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    return env_update.get("TRANSFORMERS_CACHE")


def _load_tokenizer(args: argparse.Namespace, cache_dir: Optional[str]):
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        trust_remote_code=False,
        cache_dir=cache_dir,
        use_fast=True,
        local_files_only=args.offline,
    )
    if (
        getattr(tokenizer, "pad_token_id", None) is None
        and getattr(tokenizer, "eos_token", None) is not None
    ):
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def _load_hf_model(
    args: argparse.Namespace, torch_dtype: torch.dtype, cache_dir: Optional[str]
):
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        dtype=torch_dtype,
        trust_remote_code=False,
        cache_dir=cache_dir,
        device_map=None,
        attn_implementation="sdpa",
        local_files_only=args.offline,
    )
    model.to(args.device)
    model.eval().requires_grad_(False)
    if hasattr(model, "config"):
        model.config.use_cache = False
    return model


def _run_lm_eval(args: argparse.Namespace, model, tokenizer, session=None):
    # Every backend shares the same batch policy and evaluation lifetime.
    if session is None:
        from twinquant.evaluation.session import EvaluationSession

        with EvaluationSession() as local_session:
            return _run_lm_eval(args, model, tokenizer, session=local_session)
    preparation_started = time.perf_counter()
    try:
        from lm_eval.evaluator import simple_evaluate
        from lm_eval.utils import handle_non_serializable, make_table
        from twinquant.evaluation.tasks import task_manager as create_task_manager
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "lm_eval is not installed. Install lm-eval in the active environment or set LM_EVAL_HARNESS_PATH."
        ) from exc

    lm = session.get_lm(args, model, tokenizer)
    tasks = _task_list(args.tasks)
    task_manager = (
        session.task_manager(args.include_path, names=tasks)
        if session
        else create_task_manager(tasks, args.include_path)
    )
    selected_samples = None
    args.shard_metadata = None
    if (
        args.sample_shard is not None
        or session is not None
        or args.sample_ids is not None
    ):
        if args.sample_shard is not None and len(tasks) != 1:
            raise ValueError("Evaluate one task per shard")
        from lm_eval.tasks import get_task_dict
        from twinquant.evaluation.shards import shard_samples

        task_objects = (
            session.task_objects(tasks, args.include_path)
            if session
            else get_task_dict(tasks, task_manager=task_manager)
        )
        if args.sample_shard is not None:
            selected_samples, args.shard_metadata = shard_samples(
                task_objects[tasks[0]], tasks[0], args.sample_shard
            )
        if args.sample_ids is not None:
            if args.sample_shard is not None or args.limit is not None:
                raise ValueError("sample-ids cannot be combined with shard/limit")
            selected_samples = json.loads(Path(args.sample_ids).read_text())
            if set(selected_samples) != set(task_objects):
                raise ValueError("sample-ids task mismatch")
        tasks = list(task_objects.values())
        if hasattr(lm, "choice_tasks"):
            lm.choice_tasks = task_objects
    before_forward = session.forward_timer.stats() if session is not None else {}
    before_batch = lm.stats() if hasattr(lm, "stats") else {}
    preparation_seconds = time.perf_counter() - preparation_started
    scoring_started = time.perf_counter()
    results = simple_evaluate(
        model=lm,
        tasks=tasks,
        num_fewshot=args.num_fewshot,
        batch_size=args.batch_size,
        device=args.device,
        limit=args.limit,
        samples=selected_samples,
        log_samples=bool(args.log_samples),
        task_manager=task_manager,
        bootstrap_iters=0,
    )

    if results is None:
        raise RuntimeError("lm-eval returned no results.")

    scoring_seconds = time.perf_counter() - scoring_started
    after_forward = session.forward_timer.stats() if session is not None else {}
    args.phase_timing = {
        "task_preparation_seconds": preparation_seconds,
        "evaluation_seconds": scoring_seconds,
        **{k: after_forward[k] - before_forward[k] for k in after_forward},
    }
    args.batch_stats = lm.stats() if hasattr(lm, "stats") else {}
    if before_batch:
        for key in (
            "batch_probe_seconds",
            "oom_retries",
            "valid_input_tokens",
            "padded_input_tokens",
            "scored_requests",
            "scoring_seconds",
            "reused_probe_batches",
            "stable_requests",
            "stable_seconds",
        ):
            args.batch_stats[key] -= before_batch[key]
        args.batch_stats["batch_probe_attempts"] = args.batch_stats[
            "batch_probe_attempts"
        ][len(before_batch["batch_probe_attempts"]) :]
        args.batch_stats["actual_batches"] = {
            key: count - before_batch["actual_batches"].get(key, 0)
            for key, count in args.batch_stats["actual_batches"].items()
            if count > before_batch["actual_batches"].get(key, 0)
        }
    args.graph_stats = (
        session.graph.stats()
        if session is not None and session.graph is not None
        else None
    )
    serialization_started = time.perf_counter()

    output_path = Path(args.output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    document_samples = {
        "enabled": False,
        "path": "",
        "aggregation_audit": {},
    }
    if args.log_samples:
        from twinquant.evaluation.samples import (
            normalize_lm_eval_samples,
            validate_logged_sample_aggregation,
            write_document_samples,
        )

        perplexity_tasks = {
            name
            for name, metrics in results["results"].items()
            if "word_perplexity,none" in metrics
        }
        word_payload = {
            **results,
            "results": {
                k: v for k, v in results["results"].items() if k in perplexity_tasks
            },
            "samples": {
                k: v for k, v in results["samples"].items() if k in perplexity_tasks
            },
        }
        normalized = normalize_lm_eval_samples(word_payload) if perplexity_tasks else []
        aggregation_audit = (
            validate_logged_sample_aggregation(word_payload, normalized)
            if perplexity_tasks
            else {}
        )
        raw = [
            {"task": name, **item}
            for name, records in results["samples"].items()
            if name not in perplexity_tasks
            for item in records
        ]
        samples_path = (
            Path(args.samples_output_path).resolve()
            if args.samples_output_path
            else output_path.with_suffix(".samples.jsonl")
        )
        if raw:
            temporary = samples_path.with_suffix(".jsonl.tmp")
            temporary.write_text(
                "".join(
                    json.dumps(r, ensure_ascii=False, default=handle_non_serializable)
                    + "\n"
                    for r in [*normalized, *raw]
                )
            )
            temporary.replace(samples_path)
        else:
            write_document_samples(samples_path, normalized)
        document_samples = {
            "enabled": True,
            "path": str(samples_path),
            "aggregation_audit": aggregation_audit,
            "format": "raw_lm_eval" if raw else "normalized_word_perplexity",
        }
    temporary_output = output_path.with_suffix(".json.tmp")
    temporary_output.write_text(
        json.dumps(
            results, ensure_ascii=False, indent=2, default=handle_non_serializable
        )
    )
    temporary_output.replace(output_path)
    args.phase_timing["serialization_seconds"] = (
        time.perf_counter() - serialization_started
    )

    print(make_table(results))
    if "groups" in results:
        print(make_table(results, "groups"))
    return results, output_path, document_samples


def run(config, *, session=None, stop_requested=None):
    from twinquant.evaluation.session import EvaluationSession
    from twinquant.inference.artifacts import load_inference
    from twinquant.evaluation.profiles import artifact_identity, tokenizer_identity

    if session is None:
        with EvaluationSession() as owned:
            return run(config, session=owned, stop_requested=stop_requested)
    started = time.perf_counter()
    _setup_logging()
    values = asdict(config)
    values.update(
        include_path="",
        trust_remote_code=False,
        scoring="streamed",
        num_fewshot=0,
        samples_output_path="",
        stop_requested=stop_requested,
    )
    args = argparse.Namespace(**values)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(8)
    if str(args.device).startswith("cuda"):
        torch.cuda.set_device(args.device)
    cache_dir = _configure_cache(args)
    native = args.model_type == "int4"
    remote = args.runtime == "sglang"
    args.backend = "sglang" if remote else ("int4_cuda" if native else "hf")
    key = (
        str(Path(args.model_path).resolve()),
        args.device,
        args.dtype,
        args.model_type,
        args.gpus, args.runtime, args.attention_backend, args.prefill_attention_backend, args.decode_attention_backend,
        args.max_length if remote else None, args.sglang_python if remote else None,
    )
    reused = session.key is not None
    if reused and session.key != key:
        raise ValueError("A session cannot switch deployment or device")
    if reused:
        model, tokenizer = session.model, session.tokenizer
    else:
        tokenizer = _load_tokenizer(args, cache_dir)
        if remote:
            from twinquant.evaluation.sglang import ScoringProxy
        model = ScoringProxy(args) if remote else (
            load_inference(
                args.model_path, device=args.device, dtype=_dtype(args.dtype)
            )
            if native
            else _load_hf_model(args, _dtype(args.dtype), cache_dir)
        )
        if args.gpus and len(args.gpus.split(",")) > 1:
            from twinquant.evaluation.parallel import place_evaluation_model

            place_evaluation_model(model, ["cuda:" + x for x in args.gpus.split(",")])
        session.bind(key, model, tokenizer)
    loading = time.perf_counter() - started
    results, output, samples = _run_lm_eval(args, model, tokenizer, session)
    stats = args.batch_stats
    meta = dict(
        model_path=str(args.model_path),
        model_type=args.model_type,
        model_family=model.config.model_type,
        dtype=args.dtype,
        device=args.device,
        gpus=args.gpus,
        tasks=args.tasks,
        max_length=args.max_length,
        batch_size=args.batch_size,
        num_fewshot=0,
        limit=args.limit,
        output_path=str(output),
        eval_backend=args.backend,
        kernel_backend="sm90_integer_gs32" if native else "hf",
        native_integer_gemm=native,
        numeric_contract="gs32_integer_dot_fp32_scaled_accumulation_v1"
        if native
        else "hf",
        artifact_identity=artifact_identity(args.model_path),
        tokenizer_identity=tokenizer_identity(args.model_path),
        tokenizer_path=str(args.model_path),
        tokenizer_class=type(tokenizer).__name__,
        deterministic_algorithms=True,
        allow_tf32=False,
        use_cache=remote,
        runtime=args.runtime,
        runtime_identity=stats.get("worker_identity"),
        timing_eligible=not remote,
        apply_chat_template=False,
        bootstrap_iters=0,
        log_samples=args.log_samples,
        offline=args.offline,
        cache_root=str(args.data_cache),
        document_samples=samples,
        cuda_graph=args.graph_stats,
        timing=dict(
            loading_seconds=loading,
            total_seconds=time.perf_counter() - started,
            session_reused=reused,
            **args.phase_timing,
        ),
        software_versions={
            n: version(n) for n in ("torch", "transformers", "lm-eval", "datasets")
        },
    )
    from lm_eval.defaults import DEFAULT_RANDOM_SEED, DEFAULT_OTHER_SEED

    meta["random_seeds"] = dict(
        random=DEFAULT_RANDOM_SEED,
        numpy=DEFAULT_OTHER_SEED,
        torch=DEFAULT_OTHER_SEED,
        fewshot=DEFAULT_OTHER_SEED,
    )
    for name in (
        "preserve_sequence_gemm",
        "preserve_sequence_norm",
        "preserve_sequence_attention",
        "native_choice_guard",
        "batch_search_policy",
        "batch_candidates",
        "scoring_backend",
        "head_batching",
    ):
        meta[name] = stats.get(name)
    if native:
        meta["deployment"] = model.deployment_metadata
        meta["native_weight_identity"] = model.deployment_metadata["manifest_sha256"]
    if args.shard_metadata is not None:
        meta["sample_shard"] = args.shard_metadata
    from twinquant.artifacts.io import atomic_json

    atomic_json(output.with_suffix(".meta.json"), meta)
    return results
