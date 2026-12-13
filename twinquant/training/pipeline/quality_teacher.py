"""Immutable native-teacher targets shared by source-QAT quality candidates."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

import torch
from torch.nn import functional as F

from twinquant.artifacts.io import atomic_json, atomic_save, load
from twinquant.training.stages.runtime import FullTeacherTargets, token_hash
from twinquant.training.moe.quality import token_positions

FORMAT = "moe_quality_teacher_v1"


def cache_identity(root, spec, train, valid):
    from twinquant.training.pipeline.manifest import digest
    return {"format": FORMAT, "source": spec["gptq_source"]["fingerprint"],
            "blocks": [digest(b) for b in train + valid], "train_count": len(train),
            "tokens_per_layer": 128, "coordinates": "native_moe_output @ saved_R1"}


def ensure_teacher(root, spec, env):
    from twinquant.training.pipeline.manifest import qat_inputs, digest
    from twinquant.processes import stop_worker
    from twinquant.paths import PROJECT_ROOT

    train, valid, _ = qat_inputs(root, spec)
    identity = cache_identity(root, spec, train, valid)
    cache = root.parent / ".moe_quality_teacher" / digest(identity)
    cache.mkdir(parents=True, exist_ok=True)
    link = root / "data/quality_teacher"
    if not link.exists():
        link.symlink_to(cache, target_is_directory=True)
    if link.resolve() != cache.resolve():
        raise ValueError("Unexpected quality teacher cache destination")
    with (cache / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        manifest = cache / "manifest.json"
        if manifest.exists():
            value = json.loads(manifest.read_text())
            if value["identity"] != identity or any(not (cache / f).is_file() for f in value["files"]):
                raise ValueError("Quality teacher cache identity or files changed")
            return
        print(f"Preparing native teacher targets: {cache}", flush=True)
        command = [sys.executable, "-m", "torch.distributed.run", "--standalone",
                   f"--nproc_per_node={len(spec['settings']['gpus'])}", "--module",
                   "twinquant.training.pipeline.quality_teacher", "--run-root", str(root)]
        with (root / "logs/quality_teacher.log").open("a") as log:
            process = subprocess.Popen(command, env=env, cwd=PROJECT_ROOT,
                                       stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                while True:
                    try:
                        code = process.wait(timeout=30)
                        break
                    except subprocess.TimeoutExpired:
                        completed = len(list((cache / "train").glob("*.pt"))) + len(list((cache / "valid").glob("[0-9]*.pt")))
                        print(f"Native teacher targets: {completed}/{len(train) + len(valid)}", flush=True)
            except BaseException:
                stop_worker(process)
                raise
        if code or not manifest.exists():
            raise RuntimeError(f"Teacher target preparation failed; inspect {root / 'logs/quality_teacher.log'}")


@torch.no_grad()
def prepare(root):
    import torch.distributed as dist
    from datetime import timedelta
    from twinquant.training.pipeline.manifest import read, qat_inputs
    from twinquant.adapters import get_adapter

    spec = read(root / "pipeline.json")
    train, valid, _ = qat_inputs(root, spec)
    cache = root / "data/quality_teacher"
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl", device_id=device, timeout=timedelta(minutes=10))
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    torch.manual_seed(spec["seed"])
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = get_adapter("qwen3_moe").load_native(spec["paths"]["model"]).to(device)
    rotation = load(root / "gptq/prepared/root.pt", mmap=True)["R1.weight"].to(device).float()
    eye = torch.eye(rotation.shape[0], device=device)
    orthogonality = float((rotation.T @ rotation - eye).norm() / eye.norm())
    if orthogonality > 1e-4:
        raise ValueError(f"Saved global R1 is not orthogonal: {orthogonality}")
    if local_rank == 0:
        atomic_save(cache / "valid/head.pt", {k: v.cpu() for k, v in model.lm_head.state_dict().items()})
    hooks, captured = [], {}
    current = {}

    def router_hook(index):
        def capture(module, args, output):
            logits = output[0] if isinstance(output, tuple) else output
            captured[index]["router"] = logits.reshape(-1, logits.shape[-1])[current["positions"]].cpu()
        return capture

    def output_hook(index):
        def capture(module, args, output):
            value = output[0] if isinstance(output, tuple) else output
            raw = value.reshape(-1, value.shape[-1])[current["positions"]].float()
            mapped = raw @ rotation
            error = float((mapped @ rotation.T - raw).norm() / raw.norm().clamp_min(1e-12))
            current["mapping_error"] = max(current["mapping_error"], error)
            if error > 1e-4:
                raise ValueError("Teacher MoE coordinate round-trip failed")
            captured[index]["output"] = mapped.to(value.dtype).cpu()
        return capture

    for i, layer in enumerate(model.model.layers):
        hooks.extend((layer.mlp.gate.register_forward_hook(router_hook(i)),
                      layer.mlp.register_forward_hook(output_hook(i))))
    def head_hook(module, args):
        current["hidden"] = args[0].detach()
    hooks.append(model.lm_head.register_forward_pre_hook(head_hook))
    checks = []
    try:
        for i in range(local_rank, len(train) + len(valid), world):
            block = (train + valid)[i]
            positions = token_positions(block).to(device)
            captured = {layer: {"positions": positions.cpu()} for layer in range(len(model.model.layers))}
            current = {"positions": positions, "mapping_error": 0.0}
            logits = model(torch.tensor([block["input_ids"]], device=device), use_cache=False).logits
            hidden = current["hidden"]
            restored = F.linear(hidden, model.lm_head.weight, model.lm_head.bias)
            if not torch.equal(logits, restored):
                raise ValueError("Native teacher head reconstruction is not exact")
            record = {"layers": captured, "tokens": token_hash(block)}
            if i >= len(train):
                record["hidden"] = hidden.cpu()
            split, index = ("train", i) if i < len(train) else ("valid", i - len(train))
            atomic_save(cache / split / f"{index:05d}.pt", record)
            checks.append({"block": i, "coordinate_round_trip": current["mapping_error"], "head_exact": True})
            print(f"Teacher rank {local_rank}: {split}/{index}", flush=True)
            del logits, restored, hidden
    finally:
        for handle in hooks:
            handle.remove()
    atomic_json(cache / f"checks_rank{local_rank}.json", checks)
    if world > 1:
        dist.barrier()
    if local_rank == 0:
        identity = cache_identity(root, spec, train, valid)
        atomic_json(cache / "valid/manifest.json", {
            "identity": {"format": 1, "identity": identity, "tokens": [token_hash(b) for b in valid]},
            "logits_exact": True, "files": ["head.pt", *(f"{i:05d}.pt" for i in range(len(valid)))]})
        files = ["valid/head.pt", "valid/manifest.json"]
        files += [f"train/{i:05d}.pt" for i in range(len(train))]
        files += [f"valid/{i:05d}.pt" for i in range(len(valid))]
        atomic_json(cache / "manifest.json", {"identity": identity, "files": files,
                                             "rotation_orthogonality": orthogonality})
    if world > 1:
        dist.destroy_process_group()


class QualityTeacher(FullTeacherTargets):
    def __init__(self, train_root, quality_root):
        super().__init__(train_root)
        self.quality_root = Path(quality_root)
        self.validation = FullTeacherTargets(self.quality_root / "valid")
        self.quality_metrics = self.validation.quality_metrics = True

    def auxiliary(self, block, index):
        record = load(self.quality_root / "train" / f"{index:05d}.pt", mmap=True)
        if record["tokens"] != token_hash(block):
            raise ValueError("Auxiliary teacher token identity mismatch")
        return record["layers"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    prepare(parser.parse_args().run_root)
