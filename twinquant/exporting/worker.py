"""Isolated export worker. CUDA visibility is set by the export launcher."""
import argparse
import json
import os
from pathlib import Path
import random
import time
import torch

from twinquant.artifacts.io import atomic_json, load
from twinquant.processes import interrupt_on_terminate
from twinquant.training.pipeline.manifest import qat_inputs, source_model, devices_for, validate_source
from twinquant.training.stages.qat.checkpoint import load_training, SNAPSHOT_FORMAT
from twinquant.training.stages.runtime import place_model, remove_placement
from twinquant.training.stages.rotation.runner import clear_memory
from twinquant.training.stages.qat.transforms import materialize_transforms


def validate_snapshot(payload, spec, identity):
    if payload["format"] != SNAPSHOT_FORMAT or payload["identity"] != identity:
        raise ValueError("Source-relative QAT snapshot identity mismatch")
    width = spec["settings"]["training"]["window_size"]
    base_windows = (spec["layout"]["depth"] + width - 1) // width
    windows = base_windows * (2 if spec["settings"]["training"].get("second_pass_steps", 0) > 0 else 1)
    progress = payload["progress"]
    if progress.get("failure") or progress["window"] != windows or progress["current"] is not None:
        raise ValueError("Cannot export incomplete window training")


def export_run(root, spec):
    validate_source(root, spec)
    train, _, identity = qat_inputs(root, spec)
    payload = load(root / "qat/training.pt")
    validate_snapshot(payload, spec, identity)
    from twinquant.kernels.runtime import _device

    for index in range(len(spec["settings"]["gpus"])):
        _device(index)
    print("Export: loading the selected QAT transforms", flush=True)
    model = source_model(root, spec, live=True)
    load_training(root / "qat/training.pt", model, identity, payload=payload)
    model.eval().requires_grad_(False)
    ids = train[0]["input_ids"]
    lengths = sorted({min(n, len(ids)) for n in (64, 1024, 3840)})
    from twinquant.exporting.parity import ExportProbes

    probes = ExportProbes(ids, lengths, root / "performance/export_parity.json")
    print("Export: checking transform folding under training arithmetic", flush=True)
    probes.run(model, "live")
    materialize_transforms(model)
    probes.run(model, "materialized")
    # Establish the deployment arithmetic before comparing serialization.
    from transformers import AutoTokenizer
    from twinquant.training.modeling.integer import configure_arithmetic
    from twinquant.exporting.convert import materialize_integer
    from twinquant.inference.artifacts import save_inference, load_inference, checksum

    print("Export: checking signed integer materialization", flush=True)
    configure_arithmetic(model, "integer")
    deployment_probes = ExportProbes(ids, lengths, root / "performance/integer_export_parity.json")
    deployment_probes.run(model, "live")
    materialize_integer(model)
    deployment_probes.run(model, "materialized")
    remove_placement(model)
    target = root / "final"
    tokenizer = AutoTokenizer.from_pretrained(spec["paths"]["model"], local_files_only=True)
    if not (target / "twinquant.json").exists():
        print("Export: writing deployment shards", flush=True)
        save_inference(model, tokenizer, target)
    del model, payload
    clear_memory()
    print("Export: checking reloaded integer logits", flush=True)
    restored = load_inference(target)
    place_model(restored, devices_for(spec))
    checks = deployment_probes.run(restored, "reloaded")
    result = {
        "status": "exported",
        "synthetic_smoke": spec["settings"]["smoke"],
        "fingerprint": checksum(target / "twinquant.json"),
        "checkpoint": str(target),
        "export_logits_exact": checks,
        "artifacts": ["final"],
    }
    atomic_json(target / "final_result.json", result)
    atomic_json(root / "final_result.json", {**result, "model_root": str(target)})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.run_root.resolve()
    spec = json.loads((root / "pipeline.json").read_text())
    spec["settings"]["gpus"] = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 8)))
    torch.manual_seed(spec["seed"])
    random.seed(spec["seed"])
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    started = time.monotonic()
    status, error = "failed", None
    try:
        with interrupt_on_terminate():
            result = export_run(root, spec)
        status = "complete"
        print(f"Export finished: {result['checkpoint']}", flush=True)
    except BaseException as exc:
        status = "interrupted" if isinstance(exc, (InterruptedError, KeyboardInterrupt)) else "failed"
        error = str(exc)
        raise
    finally:
        atomic_json(root / "performance/export_runtime.json", {
            "status": status, "seconds": time.monotonic() - started, "error": error,
            "peak_allocated_bytes": [torch.cuda.max_memory_allocated(i)
                                     for i in range(torch.cuda.device_count())],
        })


if __name__ == "__main__":
    main()
