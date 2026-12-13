"""Shared document workers and contiguous layer placement for evaluation."""

from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import subprocess
import sys


def choose_parallel(config):
    if config.parallel != "auto":
        return config.parallel
    import torch
    from twinquant.adapters.config import model_config
    from twinquant.adapters import resolve_adapter

    if config.model_type == "int4":
        from twinquant.inference.artifacts import estimate_nbytes

        estimate = estimate_nbytes(config.model_path) + 8 * 1024**3
    else:
        cfg = model_config(config.model_path)
        layout = resolve_adapter(cfg).layout(cfg)
        parameters = layout.depth * sum(a * b for a, b in layout.shapes().values())
        estimate = 2 * parameters + 4 * cfg.vocab_size * layout.hidden
    from twinquant.evaluation.batching import headroom

    fits = all(
        estimate + headroom("cuda:" + i) < torch.cuda.mem_get_info("cuda:" + i)[0]
        for i in config.gpus.split(",")
    )
    return "data" if fits else "layer"


def place_evaluation_model(model, devices):
    import torch

    def move_tree(value, device):
        if isinstance(value, torch.Tensor):
            return value.to(device)
        if isinstance(value, tuple):
            return tuple(move_tree(x, device) for x in value)
        if isinstance(value, list):
            return [move_tree(x, device) for x in value]
        if isinstance(value, dict):
            return {k: move_tree(v, device) for k, v in value.items()}
        return value

    if model.lm_head.weight is model.model.embed_tokens.weight:
        model.lm_head.weight = torch.nn.Parameter(
            model.lm_head.weight.detach().clone(), requires_grad=False
        )
        # HFLM calls tie_weights() again during initialization. Keep the equal
        # copies independent so their cross-device placement remains valid.
        model.config.tie_word_embeddings = False
    handles = []

    def place(module, device):
        module.to(device)

        def route(_module, args, kwargs):
            return move_tree(args, device), move_tree(kwargs, device)

        handles.append(
            module.register_forward_pre_hook(route, with_kwargs=True, prepend=True)
        )

    model.model.embed_tokens.to(devices[0])
    model.model.rotary_emb.to(devices[0])
    if hasattr(model, "R1"):
        model.R1.to(devices[0])
    layers = model.model.layers
    for index, layer in enumerate(layers):
        place(
            layer, devices[min(index * len(devices) // len(layers), len(devices) - 1)]
        )
    place(model.model.norm, devices[-1])
    place(model.lm_head, devices[-1])
    object.__setattr__(model, "_pipeline_placement", handles)
    return model


def evaluate_parallel(config):
    from twinquant.evaluation.api import evaluate, EvaluationResult
    from twinquant.artifacts.io import atomic_json
    from twinquant.evaluation.shards import TaskAuditor, merge_shards
    from twinquant.data.cache import setup_hf_cache_env

    os.environ.update(
        setup_hf_cache_env(str(config.data_cache), offline=config.offline)
    )

    mode = choose_parallel(config)
    if mode == "layer":
        return evaluate(replace(config, parallel="layer"))
    if config.sample_shard is not None:
        raise ValueError("Choose one GPU when supplying an explicit sample-shard")
    devices = config.gpus.split(",")
    root = config.output_path.with_suffix("")
    root.mkdir(parents=True, exist_ok=True)
    from twinquant.processes import interrupt_on_terminate, stop_worker
    import time

    processes = []
    with interrupt_on_terminate():
        try:
            for index, device in enumerate(devices):
                worker = replace(
                    config,
                    device="cuda:" + device,
                    gpus=device,
                    parallel="layer",
                    log_samples=True,
                )
                values = {
                    key: str(value) if isinstance(value, Path) else value
                    for key, value in asdict(worker).items()
                }
                values.update(
                    worker_index=index, worker_count=len(devices), worker_root=str(root)
                )
                path = root / f"worker_{index}.json"
                atomic_json(path, values)
                log = (root / f"worker_{index}.log").open("a")
                process = subprocess.Popen(
                    [sys.executable, "-m", __name__, str(path)],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env=os.environ.copy(),
                    start_new_session=True,
                )
                log.close()
                processes.append(process)
            while True:
                codes = [process.poll() for process in processes]
                if any(code not in (None, 0) for code in codes):
                    raise RuntimeError(f"Evaluation workers failed: {codes}; logs: {root}")
                if all(code == 0 for code in codes):
                    break
                time.sleep(1)
        except BaseException:
            for process in processes:
                if process.poll() is None:
                    stop_worker(process, grace_seconds=5)
            raise
    auditor = TaskAuditor()
    results, metadata, configs, versions, counts, samples = {}, {}, {}, {}, {}, {}
    for task in config.tasks.split(","):
        paths = [root / str(index) / f"{task}.json" for index in range(len(devices))]
        output = root / f"{task}.json"
        merge_shards(paths, output, task, auditor=auditor)
        payload = json.loads(output.read_text())
        meta = json.loads(output.with_suffix(".meta.json").read_text())
        results.update(payload["results"])
        configs.update(payload["configs"])
        versions.update(payload["versions"])
        counts.update(payload["n-samples"])
        samples.update(payload["samples"])
        metadata[task] = meta
    payload = {
        "results": results,
        "configs": configs,
        "versions": versions,
        "n-samples": counts,
        "samples": samples,
    }
    meta = next(iter(metadata.values())).copy()
    meta.update(
        tasks=config.tasks, task_metadata=metadata, gpus=config.gpus, parallel="data"
    )
    meta.pop("sample_shard", None)
    if "wikitext" in samples:
        from twinquant.evaluation.samples import normalize_lm_eval_samples

        # The harness normalization accepts only PPL samples.
        records = normalize_lm_eval_samples(
            {"samples": {"wikitext": samples["wikitext"]}}
        )
        path = config.output_path.with_suffix(".samples.jsonl")
        path.write_text("".join(json.dumps(record) + "\n" for record in records))
    atomic_json(config.output_path, payload)
    atomic_json(config.output_path.with_suffix(".meta.json"), meta)
    return EvaluationResult(
        payload, config.output_path, config.output_path.with_suffix(".meta.json")
    )


def worker(path):
    from twinquant.evaluation.config import EvalConfig
    from twinquant.evaluation.api import evaluate
    from twinquant.evaluation.session import EvaluationSession

    values = json.loads(Path(path).read_text())
    index, count, root = (
        values.pop(k) for k in ("worker_index", "worker_count", "worker_root")
    )
    for name in ("model_path", "output_path", "data_cache", "sample_ids"):
        if values.get(name) is not None:
            values[name] = Path(values[name])
    cfg = EvalConfig(**values)
    with EvaluationSession() as session:
        for task in cfg.tasks.split(","):
            output = Path(root) / str(index) / f"{task}.json"
            evaluate(
                replace(
                    cfg,
                    tasks=task,
                    sample_shard=f"{index}/{count}",
                    output_path=output,
                    log_samples=True,
                ),
                session=session,
            )


if __name__ == "__main__":
    worker(sys.argv[1])
