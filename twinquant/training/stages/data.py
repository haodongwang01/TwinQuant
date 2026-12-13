"""Training data identity, sampling and rotation teacher targets."""

from __future__ import annotations
from twinquant.artifacts.io import atomic_save, load
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
import torch
from twinquant.data.splits import build_splits
from twinquant.adapters import ModelLayout


def fingerprint(config, recipe, *, protocol=None):
    root = config.model_path.resolve()
    files = []
    for path in sorted(root.iterdir()):
        if not path.is_file():
            continue
        stat = path.stat()
        entry = [path.name, stat.st_size, stat.st_mtime_ns]
        if path.suffix in (".json", ".jinja"):
            entry.append(hashlib.sha256(path.read_bytes()).hexdigest())
        files.append(entry)
    data_files = []
    for source in (config.smooth_dataset, config.longalign_path):
        for path in sorted(source.rglob("*") if source.is_dir() else [source]):
            if path.is_file():
                stat = path.stat()
                data_files.append([str(path.resolve()), stat.st_size, stat.st_mtime_ns])
    identity = {
        "format": 1,
        "synthetic": config.phase == "smoke",
        "model_path": str(root),
        "model_files": files,
        "data_files": data_files,
        "recipe": asdict(recipe),
        "seed": config.seed,
        "down_bits": 8,
        "rank": 64,
        "group": config.group_size,
        "rotation_steps": config.options.rotation_steps,
        "strategy": config.strategy,
        "smooth_coordinate": "post_rotation",
        "compute_dtype": "bfloat16",
    }
    identity["branch_training"] = {
        "format": 1,
        "deterministic": True,
        "weight": config.options.rotation_branch_weight,
        "tokens": (
            config.options.rotation_branch_tokens if config.options.rotation_branch_weight else 0
        ),
        "reference": "prepared_fp32_same_quantized_input",
        "joint_rank_rotation": False,
        "rotation_scale_mode": "preserve",
    }
    if protocol is not None:
        identity["training_protocol"] = protocol
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return (digest, identity)


def build_data(config, recipe):
    from twinquant.data.blocks import build_blocks
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        config.model_path, local_files_only=True, use_fast=True, padding_side="right"
    )
    for flag in ("add_bos_token", "add_eos_token"):
        if hasattr(tokenizer, flag):
            setattr(tokenizer, flag, False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    data = build_blocks(
        tokenizer=tokenizer,
        wiki_dataset_path=str(config.smooth_dataset),
        longalign_path=str(config.longalign_path),
        wiki_per_long=recipe.wiki_per_long,
        block_size=recipe.block_size,
        seed=config.seed,
        wiki_validation_blocks=recipe.wiki_validation_blocks,
        wiki_validation_block_size=recipe.wiki_validation_block_size,
        wiki_train_blocks=recipe.wiki_train_blocks,
        longalign_train_blocks=recipe.longalign_train_blocks,
        longalign_holdout_blocks=recipe.longalign_holdout_blocks,
    )
    splits = build_splits(data, recipe)
    return {"splits": splits, "choices": {}, "audit": splits.audit()}


def anchor_index(global_index, recipe):
    """3:1 Wiki/LongAlign schedule, independent of rank and accumulation."""
    ratio = recipe.wiki_per_long
    cycle, slot = divmod(global_index, ratio + 1)
    if slot == ratio:
        return recipe.wiki_train_blocks + cycle % recipe.longalign_train_blocks
    return (cycle * ratio + slot) % recipe.wiki_train_blocks


def capture_forward(model, input_ids, anchors):
    captures, handles = ({}, [])
    for index in anchors:

        def hook(module, args, output, index=index):
            captures[index] = output[0] if isinstance(output, tuple) else output

        handles.append(model.model.layers[index].register_forward_hook(hook))
    try:
        output = model(input_ids=input_ids, use_cache=False, return_dict=True)
    finally:
        for handle in handles:
            handle.remove()
    return (output.logits, captures)


class TeacherRecords:
    """Load one record at a time; large hidden-state caches stay on disk."""

    def __init__(self, root, count):
        self.root, self.count = (Path(root), count)

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        if not 0 <= index < self.count:
            raise IndexError(index)
        return load(self.root / f"{index:05d}.pt")


@torch.no_grad()
def prepare_teacher(
    model,
    data,
    root,
    device,
    *,
    indices=None,
    stop_requested=None,
    temperature=2.0,
    topk=64,
    length=None,
):
    root = Path(root)
    model.eval().requires_grad_(False)
    anchors = ModelLayout.from_config(model.config).anchors
    blocks = data["splits"].train.blocks
    selected = list(range(len(blocks))) if indices is None else sorted(set(indices))
    for completed, index in enumerate(selected, 1):
        if stop_requested and stop_requested():
            raise InterruptedError("Teacher anchor preparation interrupted")
        block = blocks[index]
        path = root / "anchors" / f"{index:05d}.pt"
        if path.exists():
            continue
        ids = torch.tensor([block["input_ids"][:length]], device=device)
        logits, captures = capture_forward(model, ids, anchors)
        predicting = logits[:, :-1].float() / temperature
        top, indices = predicting.topk(min(topk, predicting.shape[-1] - 1), dim=-1)
        logp = top - predicting.logsumexp(dim=-1, keepdim=True)
        atomic_save(
            path,
            {
                "temperature": temperature,
                "indices": indices.cpu(),
                "logp": logp.cpu(),
                "blocks": {k: v.cpu() for k, v in captures.items()},
            },
        )
        if completed % 8 == 0 or completed == len(selected):
            print(f"Teacher anchors: {completed}/{len(selected)}", flush=True)
