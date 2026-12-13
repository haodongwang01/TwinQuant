"""Immutable execution profiles; development runs never imply qualification."""
from contextvars import ContextVar

PROFILES = ("eager", "decode_graph", "service", "adaptive")
DECODE_BUCKETS = (1, 2, 4, 8, 16, 32)
ADAPTIVE_DECODE_BUCKETS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32)
CAPTURING = ContextVar("twinquant_sglang_capturing", default=False)


def decode_buckets(profile):
    return ADAPTIVE_DECODE_BUCKETS if profile == "adaptive" else DECODE_BUCKETS


def profile_options(profile, *, development=False):
    if profile not in PROFILES:
        raise ValueError("Unknown execution_profile")
    if profile == "eager":
        return {}
    if profile == "adaptive":
        return dict(
            cuda_graph_backend_decode="full",
            cuda_graph_bs_decode=list(ADAPTIVE_DECODE_BUCKETS),
            cuda_graph_max_bs_decode=32,
            chunked_prefill_size=8192,
            disable_overlap_schedule=False,
        )
    if not development:
        raise ValueError(f"{profile} has no qualified model configuration; use explicit development validation")
    result = dict(
        cuda_graph_backend_decode="full",
        cuda_graph_bs_decode=list(DECODE_BUCKETS),
        cuda_graph_max_bs_decode=32,
    )
    if profile == "service":
        result.update(chunked_prefill_size=1024, disable_overlap_schedule=False)
    return result


def immutable_identity(model):
    config = model.config
    identity = tuple(getattr(config, key, None) for key in (
        "_twinquant_manifest_sha256",
        "_twinquant_config_sha256",
        "_twinquant_kernel_policy",
        "_twinquant_execution_profile",
        "_twinquant_attention_profile",
        "_twinquant_attention_split_policy",
        "_twinquant_attention_backend",
        "_twinquant_prefill_attention_backend",
        "_twinquant_decode_attention_backend",
    ))
    workspace = getattr(model, "graph_workspace", None)
    r1 = getattr(config, "_twinquant_r1_fusion", {})
    return identity + (
        r1.get("effective", "none"),
        workspace.identity() if workspace is not None else None,
    )
