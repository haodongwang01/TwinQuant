"""Frozen-weight caches used only by training, calibration and validation."""

from __future__ import annotations

from contextlib import contextmanager
import time

import torch


class FrozenProjection:
    def __init__(self, *, allow_input_grad=False):
        self.allow_input_grad = allow_input_grad
        self.clear()
        self.build_seconds = 0.0
        self.builds = 0
        self.hits = 0
        self.validation_cache = False
        self.full_training_gemm = False
        self._locations = None
        self._edges = None
        self._owners = None
        self._registries = None

    def clear(self):
        self.key = self.a = self.b = self.e = self.scale = None
        self.integer = None

    def signature(self, module, x):
        r1, r2 = module.rotations()
        smooth = module._smooth_ref() if module._smooth_ref else None
        fast = getattr(module, "_moe_metadata_fast", False)
        owners = (module, r1, r2, smooth)
        if fast:
            changed = (self._owners != owners or self._locations is None
                       or any(mapping.get(name) is not child for mapping, name, child in self._edges)
                       or any(getattr(owner, name) is not mapping or tuple(mapping) != keys
                              for owner, name, mapping, keys in self._registries))
            if changed:
                locations, edges, registries = [], [], []
                for owner in owners:
                    if owner is None:
                        continue
                    for child in owner.modules():
                        registries.extend((child, name, getattr(child, name), tuple(getattr(child, name)))
                                          for name in ("_modules", "_parameters", "_buffers"))
                        edges.extend((child._modules, name, value)
                                     for name, value in child._modules.items())
                        locations.extend((mapping, key) for mapping in (child._parameters, child._buffers)
                                         for key in mapping)
                self._owners, self._locations, self._edges = owners, locations, edges
                self._registries = registries
            tensors = [mapping[key] for mapping, key in self._locations if mapping[key] is not None]
        else:
            tensors = list(module.parameters()) + list(module.buffers())
            for owner in (r1, r2, smooth):
                if owner is not None:
                    tensors.extend(owner.parameters())
        # Detect assign=True loading, in-place updates, and moves/casts of
        # shared owners which are deliberately not registered as submodules.
        if fast and x.is_cuda:
            from twinquant.kernels.runtime import tensor_signature

            state, flags = tensor_signature(tensors)
            trainable = bool(flags & 2)
        else:
            state = tuple((id(p), p._version, p.device, p.dtype, p.requires_grad) for p in tensors)
            trainable = any(p.requires_grad for p in tensors)
        return (
            state,
            trainable,
            x.device,
            x.dtype,
            module.weight_coordinates,
            module.packed_weight_bits,
            module.train_act_groupsize, module.train_hidden_groupsize,
            module.packed_lowrank_group_size, module.packed_residual_group_size,
            module.use_learned_scales,
            module.qat_arithmetic,
            getattr(module, "numerical_mode", "qwen"),
            torch.are_deterministic_algorithms_enabled(),
            torch.backends.cuda.matmul.allow_tf32,
        )

    @torch.no_grad()
    def build(self, module, x, key):
        self.clear()
        started = time.perf_counter()
        if module.qat_arithmetic == "integer" and module.packed_weight_bits < 16:
            from twinquant.training.quantization.operands import pack_projection

            self.integer = pack_projection(module)
            self.key = key
            self.builds += 1
            self.build_seconds += time.perf_counter() - started
            return
        scale = module._smooth_ref()() if module._smooth_ref else None
        a, b = module.factors(scale)
        self.a = module.quantize(a, "l1r").to(
            torch.float16 if module.packed_weight_bits < 16 else x.dtype
        )
        self.b = module.quantize(b, "rtl2").to(x.dtype)
        self.e = torch.empty(
            (module.out_features, module.in_features), device=x.device, dtype=x.dtype
        )
        for start in range(0, module.out_features, module.residual_chunk_rows):
            end = min(start + module.residual_chunk_rows, module.out_features)
            # Bypass the packed cache: it could precede an in-place update.
            effective = module.residual_rows(start, end, scale)
            self.e[start:end].copy_(module.quantize(effective, "e", start).to(x.dtype))
        self.scale = scale.detach().clone() if scale is not None else None
        self.key = key
        self.builds += 1
        self.build_seconds += time.perf_counter() - started

    def forward(self, module, x):
        if (
            ((torch.is_grad_enabled() or module.training) and not self.allow_input_grad)
            or module.collect_factor_loss
            or module.collect_branch_loss
        ):
            self.clear()
            return None
        if module._force_identity_qdq:
            return None
        key = self.signature(module, x)
        if key[1] and (
            torch.is_grad_enabled() or not self.validation_cache
        ):
            self.clear()
            return None
        if key != self.key:
            self.build(module, x, key)
        else:
            self.hits += 1
        if self.integer is not None:
            if torch.is_grad_enabled() and x.requires_grad:
                from twinquant.training.kernels.autograd import projection

                return projection(x, self.integer)
            from twinquant.kernels.projection import integer_forward

            return integer_forward(x, **vars(self.integer))
        scaled = (x.float() / self.scale).to(x.dtype) if self.scale is not None else x
        from twinquant.training.quantization.operands import sequence_linear

        lengths = None
        xq = module.activation_qdq(scaled, module.train_act_groupsize)
        hidden = sequence_linear(xq, self.b, lengths)
        if module.packed_weight_bits < 16:
            hidden = hidden.half()
        hidden = module.activation_qdq(hidden, module.train_hidden_groupsize)
        output = sequence_linear(hidden, self.a, lengths).to(x.dtype)
        if self.full_training_gemm and torch.is_grad_enabled() and x.requires_grad:
            residual = sequence_linear(xq, self.e, lengths)
        else:
            residual = torch.cat(
                [
                    sequence_linear(
                        xq, self.e[start : start + module.residual_chunk_rows], lengths
                    )
                    for start in range(
                        0, module.out_features, module.residual_chunk_rows
                    )
                ],
                dim=-1,
            )
        return output + residual

    def nbytes(self):
        if self.integer is not None:
            return self.integer.storage_nbytes()
        return sum(
            p.numel() * p.element_size()
            for p in (self.a, self.b, self.e, self.scale)
            if p is not None
        )


def clear_training_caches(model):
    from twinquant.training.modeling.linear import iter_linears

    for _, module in iter_linears(model):
        module._clear_training_cache()
    for module in model.modules():
        if getattr(module, "_is_grouped_experts", False):
            module.clear()


def enable_fast_metadata(model):
    """Opt in only after validating the MoE execution candidate."""
    from twinquant.training.modeling.linear import iter_linears

    if model.config.model_type != "qwen3_moe":
        raise ValueError("Fast metadata guards require the isolated MoE backend")
    for _, module in iter_linears(model):
        module._moe_metadata_fast = True


@contextmanager
def frozen_weight_cache(model, *, training=False):
    from twinquant.training.modeling.linear import iter_linears

    if not training and (
        model.training or any(p.requires_grad for p in model.parameters())
    ):
        raise ValueError(
            "Training validation caches require eval() and frozen parameters"
        )
    modules = [m for _, m in iter_linears(model)]
    by_device = {}
    for m in modules:
        elements = (
            m.out_features * m.rank
            + m.rank * m.in_features
            + m.out_features * m.in_features
        )
        size = (
            int(elements * (m.packed_weight_bits / 8 + 2 / m.packed_residual_group_size))
            if (m.qat_arithmetic == "integer" and m.packed_weight_bits < 16)
            else 2 * elements
        )
        by_device[m.L1.device] = by_device.get(m.L1.device, 0) + size
    estimated = sum(by_device.values())
    for device, size in by_device.items():
        if device.type == "cuda":
            free, _ = torch.cuda.mem_get_info(device)
            # Freed dense caches remain in PyTorch's allocator. They can be
            # reused by the next window even though CUDA reports them as used.
            free += max(
                0,
                torch.cuda.memory_reserved(device)
                - torch.cuda.memory_allocated(device),
            )
            local_modules = [m for m in modules if m.L1.device == device]
            if size + 16 * 1024**3 > free and not all(
                getattr(m, "_training_weight_cache", None) for m in local_modules
            ):
                raise MemoryError(
                    f"Training cache must preserve at least 16 GiB headroom on {device}"
                )
    owned = []
    for module in modules:
        previous = getattr(module, "_training_weight_cache", None)
        if previous is not None and (previous.allow_input_grad != training):
            raise ValueError("Nested training cache modes disagree")
    for module in modules:
        if getattr(module, "_training_weight_cache", None) is None:
            module._training_weight_cache = FrozenProjection(allow_input_grad=training)
            owned.append(module)
    info = {
        "enabled": True,
        "kind": "frozen_training_weights",
        "arithmetic": getattr(getattr(model, "config", None), "qat_arithmetic", "qdq"),
        "module_count": len(modules),
        "estimated_bytes": estimated,
        "estimated_bytes_by_device": {str(k): v for k, v in by_device.items()},
        "residual_gemm": "chunked",
    }
    try:
        yield info
    finally:
        caches = [m._training_weight_cache for m in modules]
        info.update(
            materialized_bytes=sum(c.nbytes() for c in caches),
            build_seconds=sum(c.build_seconds for c in caches),
            builds=sum(c.builds for c in caches),
        )
        for module in owned:
            module._training_weight_cache.clear()
            module._training_weight_cache = None


@contextmanager
def frozen_training_cache(model, *, validation_cache=True):
    """Cache frozen quantized weights while preserving STE/input gradients.

    Trainable weights bypass the cache while gradients are enabled. Validation
    may cache them until their version changes. QDQ keeps its reference chunks;
    integer mode keeps packed codes and uses the deployment forward kernels.
    """
    if not model.training:
        raise ValueError(
            "Training cache requires train() for activation STE in the frozen suffix"
        )
    with frozen_weight_cache(model, training=True) as info:
        from twinquant.training.modeling.linear import iter_linears

        for _, module in iter_linears(model):
            module._training_weight_cache.validation_cache = validation_cache
        yield info


def configure_training_gemm(model, window_end, backend):
    """Full GEMM is confined to frozen layers after the active window."""
    from twinquant.training.modeling.linear import iter_linears

    for index, layer in enumerate(model.model.layers):
        for _, module in iter_linears(layer):
            module._training_weight_cache.full_training_gemm = (
                backend == "full" and index >= window_end
            )


def training_cache_stats(model):
    from twinquant.training.modeling.linear import iter_linears

    caches = [
        m._training_weight_cache
        for _, m in iter_linears(model)
        if getattr(m, "_training_weight_cache", None) is not None
    ]
    return {
        "cache_builds": sum(c.builds for c in caches),
        "cache_hits": sum(c.hits for c in caches),
        "cache_build_host_seconds": sum(c.build_seconds for c in caches),
    }
