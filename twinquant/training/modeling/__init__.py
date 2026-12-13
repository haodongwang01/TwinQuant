"""Training model representation, adaptation, execution contexts, and integer math."""

from twinquant.training.modeling.adapt import (
    adapt_model,
    attach_branch_references,
    checkpoint_contexts,
    decompose,
    fold_norms,
    reconstruction_positions,
)
from twinquant.training.modeling.cache import (
    FrozenProjection,
    clear_training_caches,
    configure_training_gemm,
    enable_fast_metadata,
    frozen_training_cache,
    frozen_weight_cache,
    training_cache_stats,
)
from twinquant.training.modeling.contexts import qdq_context, training_cache
from twinquant.training.modeling.linear import InputScale, NativeLinear, iter_linears

__all__ = [
    "FrozenProjection",
    "InputScale",
    "NativeLinear",
    "adapt_model",
    "attach_branch_references",
    "checkpoint_contexts",
    "clear_training_caches",
    "configure_training_gemm",
    "decompose",
    "enable_fast_metadata",
    "fold_norms",
    "frozen_training_cache",
    "frozen_weight_cache",
    "iter_linears",
    "qdq_context",
    "reconstruction_positions",
    "training_cache",
    "training_cache_stats",
]
