"""Model adaptation: norm folding, SVD decomposition, and global rotation hooks."""

from __future__ import annotations

import contextlib
import math
import weakref

import torch
from torch import nn

from twinquant.adapters import resolve_adapter
from twinquant.training.modeling.linear import (
    InputScale,
    NativeLinear,
    iter_linears,
    reconstruction_positions,
)
from twinquant.training.rotations.algebra import PolarRotateModule, RotateModule


@contextlib.contextmanager
def _restore_auxiliary_losses(model):
    # Non-reentrant checkpoint recomputation creates fresh, unused autograd
    # graphs for these module attributes. Retaining them until backward ends
    # keeps roughly a decoder's activations alive per layer on large models.
    saved = [
        (module, module.factor_loss, module.branch_loss)
        for _, module in iter_linears(model)
    ]
    try:
        yield
    finally:
        for module, factor, branch in saved:
            module.factor_loss, module.branch_loss = factor, branch


def checkpoint_contexts(model):
    """Preserve original loss outputs while discarding recomputation-only graphs."""
    return contextlib.nullcontext(), _restore_auxiliary_losses(model)


@torch.no_grad()
def attach_branch_references(model):
    """Call on prepared weights BEFORE loading training deltas or wrapping FSDP.

    Nonpersistent buffers are reconstructed from prepared on every resume. They
    are small low-rank factors, not a second dense model or optimizer parameters.
    """
    for _, module in iter_linears(model):
        if module.packed_weight_bits == 4 and not hasattr(
            module, "_branch_reference_l1"
        ):
            module.register_buffer(
                "_branch_reference_l1",
                module.L1.detach().float().clone(),
                persistent=False,
            )
            module.register_buffer(
                "_branch_reference_l2",
                module.L2.detach().float().clone(),
                persistent=False,
            )


@torch.no_grad()
def fold_norms(model):
    """Fold affine RMSNorm only; Q/K normalization and embeddings stay native."""
    if model.config.tie_word_embeddings:
        model.lm_head.weight = nn.Parameter(model.lm_head.weight.detach().clone())
        model.config.tie_word_embeddings = False
    sites = resolve_adapter(model.config).norm_sites(model)
    for norm, projections in sites:
        for projection in projections:
            projection.weight.copy_(
                (projection.weight.float() * norm.weight.float()).to(
                    projection.weight.dtype
                )
            )
        norm.weight.fill_(1)


@torch.no_grad()
def decompose(projection, rank, seed):
    """Seeded truncated SVD; residual is exact up to FP32 reconstruction error."""
    w = projection.weight.detach().float()
    rank = min(rank, *w.shape)
    with torch.random.fork_rng(devices=[w.device.index] if w.is_cuda else []):
        torch.manual_seed(seed)
        if min(w.shape) <= rank + 16:
            u, s, vh = torch.linalg.svd(w, full_matrices=False)
        else:
            u, s, v = torch.svd_lowrank(w, q=min(rank + 16, *w.shape), niter=2)
            vh = v.T
    left = u[:, :rank] * s[:rank].sqrt()
    right = s[:rank].sqrt()[:, None] * vh[:rank]
    return left.contiguous(), right.contiguous(), (w - left @ right).contiguous()


def _apply_global_rotation(rotation, value, transpose=False):
    """Frozen effective models may place their embedding and head on different GPUs."""
    if rotation.weight.device == value.device:
        return rotation(value, transpose=transpose)
    if rotation.weight.requires_grad:
        raise ValueError(
            "Trainable global rotations require the distributed warmup path"
        )
    key = (
        id(rotation.weight),
        rotation.weight._version,
        rotation.weight.device,
        value.device,
    )
    cached = getattr(rotation, "_device_copy", None)
    if cached is None or cached[0] != key:
        cached = (key, rotation.weight.detach().to(value.device))
        object.__setattr__(rotation, "_device_copy", cached)
    weight = cached[1]
    if rotation.compute_fp32:
        result = value.float() @ (weight.float().T if transpose else weight.float())
        return result.to(value.dtype)
    return value @ (weight.T if transpose else weight)


def _inputs_hook(rotation_ref):
    def rotate(module, args, kwargs):
        ids = kwargs.get("input_ids", args[0] if args else None)
        embeds = kwargs.get("inputs_embeds")
        if ids is not None and embeds is not None:
            return args, kwargs  # Let native Qwen report its input contract error.
        if embeds is None and ids is not None:
            embeds = module.embed_tokens(ids)
        if embeds is not None:
            kwargs = dict(
                kwargs, inputs_embeds=_apply_global_rotation(rotation_ref(), embeds)
            )
            if args:
                args = (None, *args[1:])
            else:
                kwargs["input_ids"] = None
        return args, kwargs

    return rotate


def _head_hook(rotation_ref):
    def rotate(module, args):
        return (
            _apply_global_rotation(rotation_ref(), args[0], transpose=True),
            *args[1:],
        )

    return rotate


def adapt_model(
    model,
    *,
    down_bits=8,
    rank=64,
    seed=0,
    initialize=True,
    decomposition_device=None,
    on_layer=None,
    group_size=None,
):
    """Adapt a native CPU model; optional CUDA scratch space bounds SVD memory."""
    adapter = resolve_adapter(model.config)
    from twinquant.kernels.layout import validate_group_size
    saved_group = getattr(model.config, "twinquant_group_size", 32)
    group_size = validate_group_size(saved_group if group_size is None else group_size)
    if not initialize and group_size != saved_group:
        raise ValueError("Prepared quantization group size mismatch")
    if adapter.family == "qwen3_moe" and group_size != 32:
        raise ValueError("GS64 currently supports dense Qwen/Llama models only")
    if group_size != 32:
        model.config.twinquant_group_size = group_size
    layout = adapter.layout(model.config)
    coordinates = getattr(model.config, "weight_coordinates", "native")
    if getattr(model.config, "qat_arithmetic", "qdq") not in ("qdq", "integer"):
        raise ValueError("QAT arithmetic must be qdq or integer")
    if coordinates not in ("native", "effective"):
        raise ValueError("weight_coordinates must be native or effective")
    if initialize and coordinates != "native":
        raise ValueError("Fresh decomposition requires native weight coordinates")
    if down_bits not in (4, 8, 16):
        raise ValueError("down_bits must be 4, 8, or 16")
    adapter.prepare_topology(model)
    if initialize:
        fold_norms(model)
    elif model.config.tie_word_embeddings:
        model.lm_head.weight = nn.Parameter(model.lm_head.weight.detach().clone())
        model.config.tie_word_embeddings = False
    model.config.use_cache = False
    model.R1 = RotateModule(torch.eye(layout.hidden, dtype=torch.float32))
    for index, layer in enumerate(adapter.layers(model)):
        layer.self_attn.R2 = RotateModule(
            torch.eye(layout.head_dim, dtype=torch.float32)
        )
        layer.smooth_attn = InputScale(layout.hidden, "cpu")
        layer.smooth_mlp = InputScale(layout.hidden, "cpu")
        if getattr(model.config, "o_input_scale", False):
            layer.smooth_o = InputScale(layout.heads * layout.head_dim, "cpu")
        projections = adapter.projections(layer)
        shapes = layout.shapes()
        decomposed = None
        if initialize and adapter.family == "qwen3_moe":
            from twinquant.training.moe.calibrate import decompose_layer

            decomposed = decompose_layer(projections, rank, seed, index, decomposition_device)
        for projection_index, (role, shape) in enumerate(shapes.items()):
            parent_name, _, leaf = role.rpartition(".")
            parent = layer.get_submodule(parent_name)
            original = projections[role]
            if tuple(original.weight.shape) != shape or original.bias is not None:
                raise ValueError(
                    f"Unexpected native-model projection at layer {index}: {role}"
                )
            module = NativeLinear(
                shape[1], shape[0], bias=False, rank=min(rank, *shape)
            )
            module.R = PolarRotateModule(
                module.rank, torch.float32, torch.device("cpu")
            )
            if initialize:
                if decomposed is not None:
                    left, right, residual = decomposed.pop(role)
                else:
                    original.to(decomposition_device or "cpu")
                    left, right, residual = decompose(
                        original, module.rank, seed + index * len(shapes) + projection_index
                    )
                module.weight = nn.Parameter(residual.cpu(), requires_grad=False)
                module._buffers.pop("L1")
                module._buffers.pop("L2")
                module.register_parameter(
                    "L1", nn.Parameter(left.cpu(), requires_grad=False)
                )
                module.register_parameter(
                    "L2", nn.Parameter(right.cpu(), requires_grad=False)
                )
            else:
                module._buffers.pop("L1")
                module._buffers.pop("L2")
                module.register_parameter(
                    "L1",
                    nn.Parameter(
                        torch.zeros(shape[0], module.rank), requires_grad=False
                    ),
                )
                module.register_parameter(
                    "L2",
                    nn.Parameter(
                        torch.zeros(module.rank, shape[1]), requires_grad=False
                    ),
                )
            module.residual_chunk_rows = max(256, layout.head_dim)
            module.packed_weight_bits = down_bits if leaf == "down_proj" else 4
            module.train_act_bits = module.packed_weight_bits
            module.train_act_groupsize = module.train_hidden_groupsize = group_size
            module.packed_lowrank_group_size = module.packed_residual_group_size = group_size
            r2 = layer.self_attn.R2 if leaf in ("v_proj", "o_proj") else None
            smooth = (
                layer.smooth_attn
                if leaf in ("q_proj", "k_proj", "v_proj")
                else (
                    layer.smooth_mlp
                    if leaf in ("gate_proj", "up_proj")
                    else (
                        getattr(layer, "smooth_o", None) if leaf == "o_proj" else None
                    )
                )
            )
            module.bind(model.R1, r2, smooth, leaf in ("o_proj", "down_proj"))
            module.weight_coordinates = coordinates
            module.qat_arithmetic = getattr(model.config, "qat_arithmetic", "qdq")
            setattr(parent, leaf, module)
        if adapter.family == "qwen3_moe":
            layer.mlp.gate.bind(model.R1, coordinates)
        if initialize:
            print(f"Model preparation: layer {index + 1}/{layout.depth}", flush=True)
            if on_layer:
                on_layer(index + 1, layout.depth)
    ref = weakref.ref(model.R1)
    model.model.register_forward_pre_hook(_inputs_hook(ref), with_kwargs=True)
    model.lm_head.register_forward_pre_hook(_head_hook(ref))
    model.requires_grad_(False)
    return model

