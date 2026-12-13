"""Device placement and compact, full-vocabulary teacher targets for fresh QAT."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from twinquant.training.modeling.linear import iter_linears
from twinquant.artifacts.io import atomic_json, atomic_save, load


def token_hash(block):
    return hashlib.sha256(json.dumps(block["input_ids"]).encode()).hexdigest()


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


def place_model(model, devices):
    """Contiguous layer placement; ordinary autograd carries boundary gradients.

    EffectiveTransform captures device-local immutable references, so placement
    must precede attaching it. Hooks also serve native forward and cached suffix.
    """
    devices = tuple(torch.device(d) for d in devices)
    if not 1 <= len(devices) <= 2 or len(set(devices)) != len(devices):
        raise ValueError("Expected one or two distinct devices")
    if any(getattr(m, "_qat_transform", None) is not None for _, m in iter_linears(model)):
        raise ValueError("Place the frozen source before attaching live transforms")
    if len(devices) > 1 and (
        any(p.requires_grad for p in model.parameters())
        or any(m.weight_coordinates != "effective" for _, m in iter_linears(model))
    ):
        raise ValueError("Layer placement requires frozen effective weights")
    remove_placement(model)
    if len(devices) == 1:
        return model.to(devices[0])
    handles = []

    def place(module, device):
        module.to(device)

        def route(module, args, kwargs):
            return move_tree(args, device), move_tree(kwargs, device)

        handles.append(module.register_forward_pre_hook(route, with_kwargs=True, prepend=True))

    if getattr(model, "R1", None) is not None:
        model.R1.to(devices[0])
    if hasattr(model, "_qat_identity"):
        model._qat_identity.to(devices[0])
    model.model.embed_tokens.to(devices[0])
    model.model.rotary_emb.to(devices[0])
    depth = len(model.model.layers)
    for i, layer in enumerate(model.model.layers):
        place(layer, devices[min(i * len(devices) // depth, len(devices) - 1)])
    place(model.model.norm, devices[-1])
    place(model.lm_head, devices[-1])
    object.__setattr__(model, "_pipeline_placement", handles)
    return model


def remove_placement(model):
    for handle in getattr(model, "_pipeline_placement", ()):
        handle.remove()
    if hasattr(model, "_pipeline_placement"):
        del model._pipeline_placement
    if hasattr(getattr(model, "R1", None), "_device_copy"):
        del model.R1._device_copy


@torch.no_grad()
def prepare_full_teacher(model, blocks, root, identity, *, stop=lambda: False):
    """Cache the LM-head inputs, not a vocabulary-sized tensor for every token."""
    root = Path(root)
    expected = {"format": 1, "identity": identity, "tokens": [token_hash(b) for b in blocks]}
    manifest = root / "manifest.json"
    if manifest.exists():
        old = json.loads(manifest.read_text())
        if old["identity"] != expected:
            raise ValueError("Full teacher cache belongs to another model or dataset")
        if not all((root / name).is_file() for name in old["files"]):
            raise ValueError("Committed teacher cache is incomplete")
        return old
    model.eval().requires_grad_(False)
    device = model.lm_head.weight.device
    atomic_save(
        root / "head.pt",
        {k: v.detach().cpu().clone() for k, v in model.lm_head.state_dict().items()},
    )
    captured = {}

    def capture(module, args):
        captured["hidden"] = args[0].detach()

    handle = model.lm_head.register_forward_pre_hook(capture)
    checks = []
    try:
        for index, block in enumerate(blocks):
            if stop():
                raise InterruptedError("Teacher preparation interrupted")
            ids = torch.tensor([block["input_ids"]], device=device)
            logits = model(ids, use_cache=False).logits
            hidden = captured.pop("hidden")
            # Use the same full sequence GEMM shape as native Qwen, without
            # changing dtype or truncating the vocabulary distribution.
            restored = F.linear(hidden, model.lm_head.weight, model.lm_head.bias)
            exact = torch.equal(logits, restored)
            if not exact:
                raise ValueError("Cached teacher head changes native logits")
            atomic_save(
                root / f"{index:05d}.pt", {"hidden": hidden.cpu(), "tokens": token_hash(block)}
            )
            checks.append(exact)
            del hidden, logits, restored
            print(f"Full teacher targets: {index + 1}/{len(blocks)}", flush=True)
    finally:
        handle.remove()
    result = {
        "identity": expected,
        "logits_exact": all(checks),
        "files": ["head.pt", *(f"{i:05d}.pt" for i in range(len(blocks)))],
    }
    atomic_json(manifest, result)
    return result


class FullTeacherTargets:
    """The frozen head plus one block of cached BF16 hidden states on demand."""

    def __init__(self, root):
        self.root = Path(root)
        self.manifest = json.loads((self.root / "manifest.json").read_text())
        self.head = load(self.root / "head.pt", mmap=True)
        self.device = None

    @torch.no_grad()
    def target(self, block, index, device):
        record = load(self.root / f"{index:05d}.pt", mmap=True)
        expected = token_hash(block)
        if expected != self.manifest["identity"]["tokens"][index] or record["tokens"] != expected:
            raise ValueError("Teacher target token identity mismatch")
        device = torch.device(device)
        if self.device != device:
            self.head = {k: v.to(device) for k, v in self.head.items()}
            self.device = device
        return F.linear(record["hidden"].to(device), self.head["weight"], self.head.get("bias"))
