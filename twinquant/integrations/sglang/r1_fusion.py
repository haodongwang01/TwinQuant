"""Load-time boundary rotations for effective untied Qwen checkpoints.

Only floating embedding/head weights change. Integer decoder operands and the
serialized checkpoint remain immutable.
"""
import hashlib
import json

MODES = ("auto", "none", "embedding", "embedding_head")
IMPLEMENTATION = "r1_boundary_fp32_chunk1024_v1"
CHUNK_ROWS = 1024
SCRATCH_LIMIT = 512 * 1024**2


def qualification_context(checkpoint, *, execution_profile, kernel_policy,
                          attention_profile, attention_split_policy,
                          attention_backend, prefill_attention_backend,
                          decode_attention_backend):
    from .compat import runtime_dependencies
    return dict(
        manifest_sha256=checkpoint.manifest_hash,
        config_sha256=checkpoint.config_hash,
        execution_profile=execution_profile,
        kernel_policy=kernel_policy,
        attention_profile=attention_profile,
        attention_split_policy=attention_split_policy,
        prefill_attention_backend=prefill_attention_backend or attention_backend,
        decode_attention_backend=decode_attention_backend or attention_backend,
        runtime_dependencies=runtime_dependencies(),
        implementation=IMPLEMENTATION,
    )


def resolve(requested, context, *, development=False, foldable=True):
    from .execution import PROFILES
    if requested not in MODES:
        raise ValueError("Unknown r1_fusion mode")
    if context["execution_profile"] not in PROFILES:
        raise ValueError("Unknown execution_profile for R1 folding: " + str(context["execution_profile"]))
    adaptive_foldable = context.get("execution_profile") == "adaptive" and bool(foldable)
    if adaptive_foldable and requested in ("auto", "embedding_head"):
        qualified = True
        effective = "embedding_head"
    elif requested == "auto":
        qualified = False
        effective = "none"
    else:
        qualified = False
        effective = requested
        if effective != "none" and not development:
            raise ValueError("Unqualified R1 folding requires explicit development")
    return dict(
        requested=requested,
        effective=effective,
        implementation=IMPLEMENTATION,
        qualified=qualified,
        context=context,
    )


def tensor_sha256(value):
    """Bound host/device copies; hash dtype/shape and logical row-major bytes."""
    import torch
    digest = hashlib.sha256()
    digest.update(json.dumps(dict(dtype=str(value.dtype), shape=list(value.shape)), sort_keys=True).encode())
    for start in range(0, len(value), CHUNK_ROWS):
        chunk = value[start:start + CHUNK_ROWS].detach().contiguous().view(torch.uint8).cpu()
        digest.update(chunk.numpy().tobytes())
    return digest.hexdigest()


def fold_weight_(weight, rotation):
    """W <- cast_dtype(FP32(W) @ R); no full-sized FP32 duplicate."""
    import torch
    if (weight.ndim != 2 or rotation.shape != (weight.shape[1], weight.shape[1]) or
            rotation.dtype != torch.float32 or weight.dtype not in (torch.bfloat16, torch.float16) or
            weight.device != rotation.device or not weight.is_contiguous() or not rotation.is_contiguous()):
        raise ValueError("R1 folding requires contiguous floating weights and same-device FP32 R1")
    scratch = min(CHUNK_ROWS, len(weight)) * weight.shape[1] * (4 + 4 + weight.element_size() + 1) + 8 * 1024**2
    if scratch > SCRATCH_LIMIT:
        raise ValueError("R1 preparation exceeds the 512 MiB scratch budget")
    previous = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        with torch.no_grad(), torch.autocast(device_type=weight.device.type, enabled=False):
            for start in range(0, len(weight), CHUNK_ROWS):
                target = weight[start:start + CHUNK_ROWS]
                transformed = target.float() @ rotation
                rounded = transformed.to(weight.dtype)
                if not torch.isfinite(rounded).all():
                    raise ValueError("Nonfinite R1 folded weight; worker must be discarded")
                target.copy_(rounded)
                del transformed, rounded
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous
    return scratch


def prepare(decoder, mode):
    """Called exactly once before decoder layers are loaded and before capture."""
    if mode not in MODES[1:]:
        raise ValueError("PackedDecoder needs a resolved R1 mode")
    if hasattr(decoder, "r1_identity"):
        raise RuntimeError("R1 weights are immutable; rebuild the worker to change folding")
    c, m = decoder.config, decoder.checkpoint.manifest
    if mode != "none":
        if (decoder.R1 is None or not m["rotation_fp32"] or
                c["model_type"] != "qwen3" or c.get("tie_word_embeddings", False) or
                c.get("weight_coordinates") != "effective"):
            raise ValueError("R1 folding requires effective untied Qwen weights and saved FP32 R1")
        if decoder.embed_tokens.weight.data_ptr() == decoder.lm_head.weight.data_ptr():
            raise ValueError("Aliased embedding/head weights cannot be folded in-place")
    scratch = 0
    if mode != "none":
        scratch = fold_weight_(decoder.embed_tokens.weight, decoder.R1.weight)
    if mode == "embedding_head":
        scratch = max(scratch, fold_weight_(decoder.lm_head.weight, decoder.R1.weight))
    decoder.r1_mode = mode
    decoder.r1_identity = dict(
        effective=mode,
        implementation=IMPLEMENTATION,
        chunk_rows=CHUNK_ROWS,
        preparation_scratch_bound_bytes=scratch,
        weight_sha256={
            name: tensor_sha256(weight)
            for name, weight in (("embedding", decoder.embed_tokens.weight), ("head", decoder.lm_head.weight))
        },
        rotation_sha256=tensor_sha256(decoder.R1.weight) if decoder.R1 is not None else None,
        external_inputs_embeds="original_coordinates_rotate_once",
    )
    if decoder.R1 is not None and mode != "embedding_head":
        from .model import RotatedLMHead
        decoder.lm_head = RotatedLMHead(decoder.lm_head, decoder.R1)


def verify_loaded(identity, selection):
    if identity["effective"] != selection["effective"]:
        raise ValueError("Worker R1 mode differs from the requested resolution")
    return dict(
        identity,
        requested=selection["requested"],
        qualified=selection["qualified"],
        context=selection["context"],
    )
