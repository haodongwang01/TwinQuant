"""Forward execution contexts (QDQ toggles and frozen weight caches)."""

from __future__ import annotations

import contextlib

from twinquant.training.modeling.cache import (
    FrozenProjection,
    clear_training_caches,
    configure_training_gemm,
    enable_fast_metadata,
    frozen_training_cache,
    frozen_weight_cache,
    training_cache_stats,
)
from twinquant.training.modeling.linear import iter_linears


@contextlib.contextmanager
def qdq_context(
    model,
    *,
    identity=False,
    factors=False,
    recovered_layer=None,
    branches=False,
    branch_tokens=128,
    valid_mask=None,
):
    previous = []
    for name, module in iter_linears(model):
        previous.append(
            (
                module,
                module._force_identity_qdq,
                module.collect_factor_loss,
                module.collect_branch_loss,
                module.branch_recon_tokens,
                module.branch_valid_mask,
            )
        )
        layer = int(name.split("layers.")[1].split(".")[0])
        module._force_identity_qdq = identity or layer == recovered_layer
        module.collect_factor_loss = factors
        module.factor_loss = None
        module.collect_branch_loss = branches
        module.branch_recon_tokens = branch_tokens
        module.branch_valid_mask = valid_mask
        module.branch_loss = None
    try:
        yield
    finally:
        for (
            module,
            old_identity,
            old_factors,
            old_branches,
            old_tokens,
            old_mask,
        ) in previous:
            module._force_identity_qdq = old_identity
            module.collect_factor_loss = old_factors
            module.factor_loss = None
            module.collect_branch_loss = old_branches
            module.branch_recon_tokens = old_tokens
            module.branch_valid_mask = old_mask
            module.branch_loss = None


@contextlib.contextmanager
def training_cache(model, *, dense=False):
    """Temporary weights for calibration and training validation.

    FSDP parameters are accessed only inside projection forward. The cache is
    unregistered, contains no dense FP32 weights, and is never used by backward.
    Conditional identity recovery bypasses it without invalidating other layers.
    """
    if dense:
        

        with frozen_weight_cache(model) as info:
            yield info
        return
    owned = []
    for _, module in iter_linears(model):
        if module._training_residual_cache is None:
            module._training_residual_cache = {}
            owned.append(module)
    try:
        yield {
            "enabled": True,
            "kind": "training_packed_residuals",
            "module_count": sum(1 for _ in iter_linears(model)),
        }
    finally:
        for module in owned:
            module._training_residual_cache = None
