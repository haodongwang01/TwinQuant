"""Opt-in grouped MoE training; module names and checkpoint tensors stay native."""

import torch
from torch.nn import functional as F

from twinquant.adapters.moe import Experts
from twinquant.training.kernels.grouped_training import integer_linear
from twinquant.kernels.runtime import pack_codes, quantize_pack
from twinquant.kernels.moe import extension


def quantized(modules, value, part):
    """Batched dynamic LSQ with the same FP16 scale rounding and clipping."""
    first = modules[0]
    masters = [m._v12_weight_scale_masters[part] for m in modules]
    if any(m.code_mode != "dynamic_lsq" for m in masters):
        raise ValueError("Grouped training requires dynamic LSQ scale masters")
    logs = torch.stack([m.log_scale for m in masters]).float()
    initial = torch.stack([m.initial_scale for m in masters])
    bounded = torch.maximum(initial * masters[0].min_multiplier,
                            torch.minimum(logs.exp(), initial * masters[0].max_multiplier))
    scales = bounded + (bounded.half().float() - bounded).detach()
    grouped = value.float().reshape(*value.shape[:-1], -1, 32)
    z = (grouped / scales[..., None]).clamp(masters[0].qmin, masters[0].qmax)
    proxy = ((z + (z.round() - z).detach()) * scales[..., None]).reshape_as(value)
    with torch.no_grad():
        codes = z.round().reshape(-1, value.shape[-1]).to(torch.int8)
        packed = pack_codes(codes, bits=first.packed_weight_bits)
        packed = packed.reshape(*value.shape[:2], -1)
    return proxy.to(value.dtype), (packed, bounded.half().contiguous())


class _RouteInputs(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, token_ids, sorted_rows):
        ctx.save_for_backward(sorted_rows)
        return inputs[token_ids]

    @staticmethod
    def backward(ctx, gradient):
        rows, = ctx.saved_tensors
        result = None
        # The reference visits experts in ascending order, so autograd adds
        # their BF16 input gradients in descending order. Atomic gather
        # backward changes this rounding and can amplify attention gradients.
        for slot in reversed(range(rows.shape[1])):
            part = gradient[rows[:, slot]]
            result = part if result is None else result + part
        return result, None, None


class GroupedTrainingExperts(Experts):
    _is_grouped_experts = True
    """GPU-only token grouping, differentiable projections, deterministic gather."""

    def __init__(self, experts):
        super().__init__(experts)
        self._prepared = {}
        self._sources = {}
        self._inference_values = self._inference_descriptors = None

    def clear(self):
        self._prepared.clear()
        self._sources.clear()
        self._inference_values = self._inference_descriptors = None

    def _apply(self, fn, recurse=True):
        self.clear()
        return super()._apply(fn, recurse=recurse)

    def train(self, mode=True):
        self.clear()
        return super().train(mode)

    def _load_from_state_dict(self, *args, **kwargs):
        self.clear()
        return super()._load_from_state_dict(*args, **kwargs)

    def _operands(self, name, x):
        modules = [getattr(expert, name) for expert in self]
        first = modules[0]
        smooth = first._smooth_ref() if first._smooth_ref else None
        scale = smooth() if smooth is not None else None
        r1, _ = first.rotations()
        if name not in self._sources:
            # Keep dictionary locations, not tensor snapshots: assign=True
            # loading replaces entries and must still invalidate the cache.
            self._sources[name] = [(mapping, key) for m in modules for owner in m.modules()
                                   for mapping in (owner._parameters, owner._buffers)
                                   for key, value in mapping.items() if value is not None]
        tensors = [mapping[key] for mapping, key in self._sources[name]]
        tensors += list(r1.parameters()) + ([] if smooth is None else list(smooth.parameters()))
        active = torch.is_grad_enabled() and any(t.requires_grad for t in tensors)
        key = (x.dtype, first.qat_arithmetic, first._force_identity_qdq,
               tuple((id(t), t._version, t.device, t.requires_grad) for t in tensors))
        cached = self._prepared.get(name)
        if not active and cached is not None and cached[0] == key:
            return cached[1]
        if active:
            self._prepared.pop(name, None)
        if first.weight_coordinates != "effective":
            raise ValueError("Grouped integer training requires effective GPTQ weights")
        # Canonical per-projection factor algebra is part of export parity:
        # batched BLAS may round an FP32 factor across a quantization tie.
        pairs = [m.factors(scale) for m in modules]
        a, b = torch.stack([p[0] for p in pairs]), torch.stack([p[1] for p in pairs])
        source = getattr(first, "_qat_transform", None)
        ratio = source.ratio(scale) if source is not None else None
        e = torch.stack([m.weight for m in modules]).float()
        if ratio is not None:
            e = e * ratio
        aq, ap = quantized(modules, a, "l1r")
        bq, bp = quantized(modules, b, "rtl2")
        eq, ep = quantized(modules, e, "e")
        value = (scale, (aq if active else None, ap),
                 (bq if active else None, bp), (eq if active else None, ep))
        if not active:
            self._prepared[name] = (key, value)
        return value

    def _projection(self, name, x, ends):
        first = getattr(self[0], name)
        scale, a, b, e = self._operands(name, x)
        scaled = x if scale is None else (x.float() / scale).to(x.dtype)
        bits = first.packed_weight_bits
        parts = quantize_pack(scaled.detach(), bits=bits)
        hidden = integer_linear(scaled, parts, b[1], ends, bits=bits,
                                output_dtype=x.dtype, proxy=b[0]).half()
        hparts = quantize_pack(hidden.detach(), bits=bits)
        low = integer_linear(hidden, hparts, a[1], ends, bits=bits,
                             output_dtype=torch.float16, proxy=a[0]).to(x.dtype)
        cache = getattr(first, "_training_weight_cache", None)
        frozen = e[0] is None and cache is not None and cache.allow_input_grad
        residual = integer_linear(scaled, parts, e[1], ends, bits=bits,
                                  output_dtype=x.dtype, proxy=e[0],
                                  input_chunk_rows=0 if frozen else first.residual_chunk_rows)
        return low + residual

    def _inference(self, inputs, indices, weights):
        values = tuple(self._operands(name, inputs) for name in ("gate_proj", "up_proj", "down_proj"))
        if self._inference_values is None or any(a is not b for a, b in zip(values, self._inference_values)):
            descriptors = []
            for expert in range(len(self)):
                row = []
                for _, a, b, e in values:
                    row.append([part[expert].data_ptr() for pair in (e[1], b[1], a[1]) for part in pair] + [0])
                descriptors.append(row)
            self._inference_descriptors = torch.tensor(descriptors, dtype=torch.int64, device=inputs.device)
            self._inference_values = values  # Keep every pointed-to allocation alive.
        first = self[0].gate_proj
        outputs = []
        for start in range(0, inputs.shape[0], 8192):
            chunk = inputs[start:start + 8192]
            packed, scales = quantize_pack(chunk, smoothing=values[0][0])
            outputs.append(extension().experts(
                packed, scales, indices[start:start + 8192].contiguous(),
                weights[start:start + 8192].contiguous(), self._inference_descriptors,
                first.in_features, first.out_features, first.rank,
                self[0].down_proj.packed_weight_bits, True, chunk.shape[0] <= 128))
        return outputs[0] if len(outputs) == 1 else torch.cat(outputs)

    def forward(self, inputs, indices, weights):
        first = self[0].gate_proj
        if first._force_identity_qdq:
            return super().forward(inputs, indices, weights)
        if first.qat_arithmetic != "integer" or first.collect_factor_loss or first.collect_branch_loss:
            raise ValueError("Grouped experts support integer final training, not rotation objectives")
        if not inputs.shape[0]:
            return inputs.clone()
        if not torch.is_grad_enabled():
            return self._inference(inputs, indices, weights)
        # Preserve the reference's slot-major row order within each expert.
        flat = indices.T.flatten()
        order = torch.argsort(flat, stable=True)
        counts = torch.zeros(len(self), device=flat.device, dtype=torch.int32)
        counts.scatter_add_(0, flat, torch.ones_like(flat, dtype=torch.int32))
        ends = counts.cumsum(0, dtype=torch.int32)
        inverse = torch.empty_like(order)
        inverse.scatter_(0, order, torch.arange(len(order), device=order.device))
        slots = indices.argsort(dim=-1, stable=True)
        rows = inverse.reshape(indices.shape[1], indices.shape[0]).T.gather(1, slots)
        routed = _RouteInputs.apply(inputs, order % inputs.shape[0], rows)
        gate = self._projection("gate_proj", routed, ends)
        up = self._projection("up_proj", routed, ends)
        result = self._projection("down_proj", F.silu(gate) * up, ends)
        sorted_weights = weights.gather(1, slots)
        output = torch.zeros_like(inputs)
        for slot in range(indices.shape[1]):
            output = output + (result[rows[:, slot]] * sorted_weights[:, slot, None]).to(inputs.dtype)
        return output


def install_grouped_training(model):
    if model.config.model_type != "qwen3_moe":
        raise ValueError("Grouped expert training is restricted to Qwen3 MoE")
    for layer in model.model.layers:
        if not isinstance(layer.mlp.experts, GroupedTrainingExperts):
            layer.mlp.experts = GroupedTrainingExperts(layer.mlp.experts)
    return model
