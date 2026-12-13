"""Incremental prefix capture and checkpointed suffix forward for QAT windows."""

from __future__ import annotations

import torch
from torch.utils.checkpoint import checkpoint


class _PrefixCaptured(Exception):
    pass


@torch.no_grad()
def capture_prefix(model, block, start):
    """Capture native mask, RoPE and hidden states before the active window."""
    if any(p.requires_grad for layer in model.model.layers[:start] for p in layer.parameters()):
        raise ValueError("Prefix must be frozen while its outputs are cached")
    from twinquant.adapters import resolve_adapter

    resolve_adapter(model.config).validate_attention(model.config)
    result = {}

    def capture(module, args, kwargs):
        result["hidden"] = args[0].detach() if args else kwargs["hidden_states"].detach()
        result["kwargs"] = {k: v for k, v in kwargs.items() if k != "hidden_states"}
        raise _PrefixCaptured()

    handle = model.model.layers[start].register_forward_pre_hook(capture, with_kwargs=True)
    try:
        ids = torch.tensor([block["input_ids"]], device=next(model.parameters()).device)
        model.model(input_ids=ids, use_cache=False)
    except _PrefixCaptured:
        return result
    finally:
        handle.remove()
    raise RuntimeError("Native Qwen forward did not visit the active window")


@torch.no_grad()
def advance_prefix(model, prefix, start, end):
    """Advance an accepted, frozen prefix using the native decoder arguments."""
    from twinquant.training.stages.runtime import move_tree

    if not 0 <= start <= end < len(model.model.layers):
        raise ValueError("Invalid prefix advancement boundary")
    if any(p.requires_grad for layer in model.model.layers[start:end] for p in layer.parameters()):
        raise ValueError("Advance prefixes only after freezing the selected window")
    hidden, kwargs = prefix["hidden"], prefix["kwargs"]
    for layer in model.model.layers[start:end]:
        hidden = layer(hidden, **kwargs)
        if isinstance(hidden, tuple):
            hidden = hidden[0]
    device = next(model.model.layers[end].parameters()).device
    return {"hidden": hidden.detach().to(device), "kwargs": move_tree(kwargs, device)}


def suffix_logits(model, prefix, start, *, checkpoint_layers=True, head_per_sequence=False,
                  quality_targets=None, quality_config=None):
    hidden, kwargs = prefix["hidden"], prefix["kwargs"]
    auxiliary = []
    for index, layer in enumerate(model.model.layers[start:], start):
        if quality_targets is not None:
            from functools import partial
            from twinquant.training.moe.quality import layer_forward, checkpoint_outputs
            forward = partial(layer_forward, layer, kwargs=kwargs,
                              target=quality_targets[index], config=quality_config)
            if checkpoint_layers and torch.is_grad_enabled():
                hidden, router, reconstruction = checkpoint_outputs(
                    checkpoint(forward, hidden, use_reentrant=False))
            else:
                hidden, router, reconstruction = forward(hidden)
            auxiliary.append((router, reconstruction))
        elif checkpoint_layers and torch.is_grad_enabled():
            hidden = checkpoint(layer, hidden, use_reentrant=False, **kwargs)
        else:
            hidden = layer(hidden, **kwargs)
        if isinstance(hidden, tuple):
            hidden = hidden[0]
    hidden = model.model.norm(hidden)
    if head_per_sequence and hidden.shape[0] > 1:
        # Prepared models rotate the head input in a module pre-hook. Calling
        # the whole module per sequence also preserves that FP32 GEMM shape.
        return torch.cat([model.lm_head(row[None]) for row in hidden])
    logits = model.lm_head(hidden)
    if quality_targets is not None:
        route = torch.stack([a.to(logits.device) for a, _ in auxiliary]).mean()
        reconstruction = torch.stack([b.to(logits.device) for _, b in auxiliary]).mean()
        return logits, route, reconstruction
    return logits


