"""Grouped training QDQ with native preparation and gradient boundaries."""

import torch
from torch.nn import functional as F

from twinquant.training.kernels.grouped_qdq import grouped_linear
from twinquant.training.moe.backend import RoutedExperts
from twinquant.training.moe.grouped_experts import _RouteInputs


class GroupedQDQExperts(RoutedExperts):
    _is_grouped_experts = True
    """Group projection GEMMs while retaining native operand preparation."""

    def __init__(self, experts):
        super().__init__(experts)
        self._qdq_prepared = {}

    def clear(self):
        self._qdq_prepared.clear()

    def _apply(self, fn, recurse=True):
        self.clear()
        return super()._apply(fn, recurse=recurse)

    def train(self, mode=True):
        self.clear()
        return super().train(mode)

    def _load_from_state_dict(self, *args, **kwargs):
        self.clear()
        return super()._load_from_state_dict(*args, **kwargs)

    def _operands(self, inputs, active, names=("gate_proj", "up_proj", "down_proj")):
        from twinquant.training.modeling.cache import FrozenProjection
        from twinquant.training.modeling.losses import normalized_mse, lowrank_product_nmse

        result, pending = {}, {}
        for name in names:
            modules = [getattr(expert, name) for expert in self]
            first = modules[0]
            smooth = first._smooth_ref() if first._smooth_ref else None
            scale = smooth() if smooth is not None else None
            guards = []
            for module in modules:
                guard = getattr(module, "_qdq_guard", None)
                if guard is None:
                    guard = module._qdq_guard = FrozenProjection(allow_input_grad=True)
                guards.append(guard.signature(module, inputs))
            trainable = torch.is_grad_enabled() and any(key[1] for key in guards)
            key = tuple(guards)
            auxiliary = first.collect_factor_loss or first.collect_branch_loss
            previous = self._qdq_prepared.get(name)
            if not trainable and not auxiliary and previous is not None and previous[0] == key:
                result[name] = previous[1]
            else:
                self._qdq_prepared.pop(name, None)
                pending[name] = dict(modules=modules, scale=scale, key=key,
                                     active=trainable or auxiliary, values=([], [], []))
        if any(part["active"] for part in pending.values()):
            active = active()
        # Preserve expert -> gate/up/down creation order. The global rotation
        # receives many FP32 contributions; projection-major preparation changes
        # their autograd accumulation order even when forward outputs match.
        for index in range(len(self)):
            for part in pending.values():
                module, scale = part["modules"][index], part["scale"]
                left, right, residual = part["values"]
                if part["active"] and not active[index]:
                    left.append(inputs.new_zeros((module.out_features, module.rank), dtype=torch.float16))
                    right.append(inputs.new_zeros((module.rank, module.in_features)))
                    residual.append(inputs.new_zeros((module.out_features, module.in_features)))
                    continue
                prepared = None
                if getattr(module, "_moe_preparation_graph", False):
                    from twinquant.training.kernels.preparation_graph import prepare

                    prepared = prepare(module, scale)
                if prepared is None:
                    a, b = module.factors(scale)
                    aq, bq = module.quantize(a, "l1r"), module.quantize(b, "rtl2")
                    if module.collect_factor_loss:
                        module.factor_loss = (normalized_mse(aq, a) + normalized_mse(bq, b)
                                              + lowrank_product_nmse(aq, bq, a, b))
                else:
                    aq, bq = prepared[:2]
                    if module.collect_factor_loss:
                        module.factor_loss = prepared[2]
                chunks = []
                for start in range(0, module.out_features, module.residual_chunk_rows):
                    end = min(start + module.residual_chunk_rows, module.out_features)
                    value = None
                    if getattr(module, "_moe_preparation_graph", False):
                        value = prepare(module, scale, part="residual", start=start, end=end)
                    quantized = (value[0] if value is not None else
                                 module.quantize(module.residual_rows(start, end, scale), "e", start))
                    chunks.append(quantized.to(inputs.dtype))
                left.append(aq.to(torch.float16 if module.packed_weight_bits < 16 else inputs.dtype))
                right.append(bq.to(inputs.dtype))
                residual.append(torch.cat(chunks))
        for name, part in pending.items():
            value = (part["scale"], *(torch.stack(values) for values in part["values"]))
            if not part["active"]:
                value = tuple(v.detach() if v is not None else None for v in value)
                self._qdq_prepared[name] = (part["key"], value)
            result[name] = value
        return result

    def _projection(self, name, inputs, ends, operands, counts):
        module = getattr(self[0], name)
        scale, a, b, e = operands[name]
        native_counts = counts() if any(value.requires_grad for value in (a, b, e)) else None
        scaled = (inputs.float() / scale).to(inputs.dtype) if scale is not None else inputs
        xq = module.activation_qdq(scaled, module.train_act_groupsize)
        hidden = grouped_linear(xq, b, ends, native_counts)
        if module.packed_weight_bits < 16:
            hidden = hidden.half()
        hidden = module.activation_qdq(hidden, module.train_hidden_groupsize)
        output = grouped_linear(hidden, a, ends, native_counts).to(inputs.dtype)
        chunks = [grouped_linear(xq, e[:, start:start + module.residual_chunk_rows].contiguous(), ends, native_counts)
                  for start in range(0, module.out_features, module.residual_chunk_rows)]
        return output + torch.cat(chunks, dim=-1)

    def forward(self, inputs, indices, weights):
        first = self[0].gate_proj
        cache = getattr(first, "_training_weight_cache", None)
        if (not inputs.is_cuda or inputs.dtype not in (torch.float16, torch.bfloat16)
                or first.qat_arithmetic != "qdq" or getattr(cache, "full_training_gemm", False)
                or first._force_identity_qdq or first.collect_branch_loss or not inputs.shape[0]):
            return super().forward(inputs, indices, weights)
        smooth = first._smooth_ref() if first._smooth_ref else None
        mixed = torch.is_grad_enabled() and smooth is not None and smooth.log_delta.requires_grad
        if mixed and (first.weight_coordinates != "effective" or first.collect_factor_loss
                      or first.qat_arithmetic != "qdq"
                      or any(p.requires_grad for expert in self for p in expert.down_proj.parameters())):
            return super().forward(inputs, indices, weights)
        flat = indices.T.flatten()
        order = torch.argsort(flat, stable=True)
        counts = torch.zeros(len(self), device=flat.device, dtype=torch.int32)
        counts.scatter_add_(0, flat, torch.ones_like(flat, dtype=torch.int32))
        ends = counts.cumsum(0, dtype=torch.int32)
        inverse = torch.empty_like(order)
        inverse.scatter_(0, order, torch.arange(len(order), device=order.device))
        slots = indices.argsort(dim=-1, stable=True)
        rows = inverse.reshape(indices.shape[1], indices.shape[0]).T.gather(1, slots)
        # Frozen suffixes never need a host routing mask. Trainable preparation
        # keeps absent gradients absent, with at most one transfer per layer.
        mask = []
        def active():
            if not mask:
                mask.append(counts.cpu().tolist())
            return mask[0]
        if mixed:
            # Keep each trainable scale's native expert-local gradient graph.
            # Only the immutable down projection uses grouped GEMMs here.
            for name in ("gate_proj", "up_proj"):
                self._qdq_prepared.pop(name, None)
            hidden, offset = [], 0
            tokens = order.remainder(inputs.shape[0])
            for expert, count in zip(self, active()):
                if count:
                    value = inputs[tokens[offset:offset + count]]
                    hidden.append(F.silu(expert.gate_proj(value)) * expert.up_proj(value))
                offset += count
            down_inputs = torch.cat(hidden)
            operands = self._operands(down_inputs, active, ("down_proj",))
        else:
            routed = _RouteInputs.apply(inputs, order.remainder(inputs.shape[0]), rows)
            operands = self._operands(routed, active)
            gate = self._projection("gate_proj", routed, ends, operands, active)
            up = self._projection("up_proj", routed, ends, operands, active)
            down_inputs = F.silu(gate) * up
        result = self._projection("down_proj", down_inputs, ends, operands, active)
        sorted_weights = weights.gather(1, slots)
        output = torch.zeros_like(inputs)
        for slot in range(indices.shape[1]):
            output = output + (result[rows[:, slot]] * sorted_weights[:, slot, None]).to(inputs.dtype)
        return output


def install_grouped_qdq(model):
    if model.config.model_type != "qwen3_moe":
        raise ValueError("Grouped QDQ is isolated to Qwen3 MoE")
    for layer in model.model.layers:
        if not isinstance(layer.mlp.experts, GroupedQDQExperts):
            layer.mlp.experts = GroupedQDQExperts(layer.mlp.experts).train(layer.training)
    return model
