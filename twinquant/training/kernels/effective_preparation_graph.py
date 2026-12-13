"""Graphs for unchanged effective QAT factors and residual chunks."""

import time

import torch

from twinquant.training.kernels.preparation_graph import PreparationGraph, _Prepare, scale_masters
from twinquant.training.stages.qat.transforms import EffectiveTransform


class _Transform(EffectiveTransform):
    def factors(self, module, scale):
        r = module.R.R()
        t = torch.eye(module.rank, device=r.device, dtype=r.dtype) + self.r0_inverse @ (r - self.r0)
        a = module.L1 @ t
        # solve_ex uses the same solve while exposing its status without a host
        # transfer inside capture. The runner checks every status before update.
        b, info = torch.linalg.solve_ex(t, module.L2, check_errors=False)
        self.error.logical_or_(info != 0)
        ratio = self.ratio(scale)
        return a, b if ratio is None else b * ratio[None, :]


class EffectiveGraph(PreparationGraph):
    def __init__(self, source, inputs, part, start, end, scaled):
        from twinquant.training.modeling import NativeLinear
        from twinquant.training.rotations.algebra import PolarRotateModule, RotateModule

        began = time.perf_counter()
        self.inputs = tuple(torch.empty_strided(value.shape, value.stride(), device=value.device,
                            dtype=value.dtype).requires_grad_(value.requires_grad) for value in inputs)
        with torch.device("meta"):
            self.owner = NativeLinear(source.in_features, source.out_features, bias=False, rank=source.rank)
            self.owner.R = PolarRotateModule(source.rank, dtype=torch.float32, device="meta")
            self.r1 = RotateModule(torch.empty(0))
        self.owner.bind(self.r1, None, None, source.transpose)
        self.owner.weight_coordinates = "effective"
        self.owner.packed_weight_bits = source.packed_weight_bits
        self.owner.use_learned_scales = True
        self.part, self.start, self.end = part, start, end
        self.factor_loss = False
        self.scale = self.inputs[-1] if scaled else None
        transform = object.__new__(_Transform)
        self.error = transform.error = torch.zeros((), device=inputs[0].device, dtype=torch.bool)
        cursor = iter(self.inputs)
        if part == "factors":
            self.owner._buffers["L1"], self.owner._buffers["L2"] = next(cursor), next(cursor)
            for name in ("Q", "A", "log_alpha"):
                self.owner.R._parameters[name] = next(cursor)
            transform.r0, transform.r0_inverse = next(cursor), next(cursor)
            parts = ("l1r", "rtl2")
        else:
            self.owner._parameters["weight"] = next(cursor)
            parts = ("e",)
        transform.d0 = next(cursor) if scaled else None
        self.owner._qat_transform = transform
        self.owner._v12_weight_scale_masters = scale_masters(source, parts, cursor)
        self.capture(inputs)
        self.setup_seconds = time.perf_counter() - began


_GRAPHS = {}


def prepare(module, scale, *, part="factors", start=0, end=0):
    source = getattr(module, "_qat_transform", None)
    if (not torch.is_grad_enabled() or not module.training or source is None
            or module.weight_coordinates != "effective" or module.qat_arithmetic != "qdq"
            or module._force_identity_qdq or module.collect_branch_loss or module.collect_factor_loss
            or module.packed_weight_bits != 4 or not module.use_learned_scales
            or any(value.requires_grad for value in (module.weight, module.L1, module.L2))
            or (source.d0 is None) != (scale is None)):
        return None
    if part == "factors":
        if not all(value.requires_grad for value in (module.R.Q, module.R.A, module.R.log_alpha)):
            return None
        inputs = [module.L1, module.L2, module.R.Q, module.R.A, module.R.log_alpha,
                  source.r0, source.r0_inverse]
        parts = ("l1r", "rtl2")
    else:
        if scale is None or not scale.requires_grad:
            return None
        inputs, parts = [module.weight], ("e",)
    if scale is not None:
        inputs.append(source.d0)
    semantics = []
    for name in parts:
        master = module._v12_weight_scale_masters[name]
        if master.code_mode != "dynamic_lsq" or master.log_scale.requires_grad or master.initial_scale.requires_grad:
            return None
        inputs.extend((master.log_scale, master.initial_scale))
        semantics.append((master.shape, master.bits, master.group_size, master.block_size,
                          master.min_multiplier, master.max_multiplier))
    if scale is not None:
        inputs.append(scale)
    if any(not value.is_cuda or value.dtype != torch.float32 or value.device != inputs[0].device
           for value in inputs):
        return None
    stream = torch.cuda.current_stream(inputs[0].device)
    key = (part, start, end, module.rank, module.in_features, module.out_features,
           scale is not None, tuple(semantics),
           tuple((value.device, value.shape, value.stride(), value.requires_grad) for value in inputs),
           stream.cuda_stream, torch.backends.cuda.matmul.allow_tf32,
           torch.are_deterministic_algorithms_enabled())
    graph = _GRAPHS.get(key)
    if graph is None:
        graph = _GRAPHS[key] = EffectiveGraph(module, inputs, part, start, end, scale is not None)
    return _Prepare.apply(graph, *inputs)


def check_errors():
    """Check and clear all captured solve statuses outside CUDA Graph replay."""
    groups = {}
    for graph in _GRAPHS.values():
        if graph.part == "factors":
            groups.setdefault(graph.error.device, []).append(graph.error)
    failed = False
    for device, values in groups.items():
        with torch.cuda.device(device):
            # A status may originate on another captured stream on this device.
            torch.cuda.synchronize(device)
            failed |= bool(torch.stack(values).any())
            for value in values:
                value.zero_()
    if failed:
        raise FloatingPointError("A captured effective-transform solve failed")


def install(model):
    if model.config.model_type != "qwen3_moe":
        raise ValueError("Effective preparation graph pilots require Qwen3 MoE")
    model._moe_effective_preparation = True
    for layer in model.model.layers:
        for expert in layer.mlp.experts:
            for role in ("gate_proj", "up_proj"):
                module = getattr(expert, role)
                module._moe_preparation_graph = module._moe_effective_preparation = True


def statistics():
    return {"graphs": len(_GRAPHS), "setup_seconds": sum(graph.setup_seconds for graph in _GRAPHS.values())}
