"""CUDA Graphs for unchanged native MoE weight preparation.

Each residual chunk remains a separate autograd operation. The replay surface
is shared by matching shapes; saved source tensors and cloned results keep
different experts and checkpoint recomputation independent.
"""

import time

import torch
from torch import nn


def scale_masters(source, parts, cursor):
    from twinquant.training.quantization.scales import LearnedPackedScaleMaster

    masters = nn.ModuleDict()
    for name in parts:
        original = source._v12_weight_scale_masters[name]
        log_scale, initial_scale = next(cursor), next(cursor)
        masters[name] = LearnedPackedScaleMaster.from_state(
            {"log_scale": log_scale, "initial_scale": initial_scale,
             "qweight": torch.empty(0, device=log_scale.device, dtype=torch.uint8)},
            shape=original.shape, bits=original.bits,
            group_size=original.group_size, block_size=original.block_size,
        )
        masters[name]._parameters["log_scale"] = log_scale
        masters[name].min_multiplier = original.min_multiplier
        masters[name].max_multiplier = original.max_multiplier
    return masters


class PreparationGraph:
    def __init__(self, source, inputs, part, start, end, scaled):
        from twinquant.training.modeling import NativeLinear
        from twinquant.training.rotations.algebra import PolarRotateModule, RotateModule

        began = time.perf_counter()
        self.inputs = tuple(torch.empty_strided(value.shape, value.stride(),
                            device=value.device, dtype=value.dtype).requires_grad_(value.requires_grad)
                            for value in inputs)
        # Meta construction avoids sampling new initialized weights or retaining
        # any source-model module, FSDP parameter, or source autograd graph.
        with torch.device("meta"):
            self.owner = NativeLinear(source.in_features, source.out_features, bias=False, rank=source.rank)
            self.owner.R = PolarRotateModule(source.rank, dtype=torch.float32, device="meta")
            self.r1 = RotateModule(torch.empty(0))
        self.owner.bind(self.r1, None, None, source.transpose)
        self.owner.packed_weight_bits = source.packed_weight_bits
        self.owner.use_learned_scales = True
        self.part, self.start, self.end = part, start, end
        self.factor_loss = source.collect_factor_loss
        self.scale = self.inputs[-1] if scaled else None
        cursor = iter(self.inputs)
        self.r1._parameters["weight"] = next(cursor)
        if part == "factors":
            self.owner._buffers["L1"], self.owner._buffers["L2"] = next(cursor), next(cursor)
            for name in ("Q", "A", "log_alpha"):
                self.owner.R._parameters[name] = next(cursor)
            parts = ("l1r", "rtl2")
        else:
            self.owner._parameters["weight"] = next(cursor)
            parts = ("e",)
        self.owner._v12_weight_scale_masters = scale_masters(source, parts, cursor)
        self.capture(inputs)
        self.setup_seconds = time.perf_counter() - began

    def capture(self, inputs):
        self.forward_graph, self.backward_graph = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        device = inputs[0].device
        current = torch.cuda.current_stream(device)
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(current)
        selected = tuple(value for value in self.inputs if value.requires_grad)
        with (torch.cuda.device(device), torch.cuda.stream(stream), torch.enable_grad(),
              torch.autograd.graph.saved_tensors_hooks(lambda value: value.detach(), lambda value: value)):
            self.copy_inputs(inputs)
            values = self.evaluate()
            self.output_gradients = tuple(torch.ones_like(value) for value in values)
            for _ in range(3):
                values = self.evaluate()
                torch.autograd.grad(values, selected, self.output_gradients)
            del values
            with torch.no_grad(), torch.cuda.graph(self.forward_graph, stream=stream):
                self.outputs = self.evaluate()
            with torch.cuda.graph(self.backward_graph, stream=stream):
                values = self.evaluate()
                self.input_gradients = torch.autograd.grad(values, selected, self.output_gradients)
            del values
        current.wait_stream(stream)
        stream.synchronize()

    def evaluate(self):
        if self.part != "factors":
            value = self.owner.residual_rows(self.start, self.end, self.scale)
            return (self.owner.quantize(value, "e", self.start),)
        from twinquant.training.modeling.losses import normalized_mse, lowrank_product_nmse

        a, b = self.owner.factors(self.scale)
        aq, bq = self.owner.quantize(a, "l1r"), self.owner.quantize(b, "rtl2")
        if self.factor_loss:
            loss = normalized_mse(aq, a) + normalized_mse(bq, b) + lowrank_product_nmse(aq, bq, a, b)
            return aq, bq, loss
        return aq, bq

    @torch.no_grad()
    def copy_inputs(self, values):
        for target, source in zip(self.inputs, values):
            target.copy_(source)


_GRAPHS = {}


class _Prepare(torch.autograd.Function):
    @staticmethod
    def forward(ctx, graph, *inputs):
        ctx.graph = graph
        ctx.save_for_backward(*inputs)
        ctx.set_materialize_grads(False)
        with torch.cuda.device(inputs[0].device):
            graph.copy_inputs(inputs)
            graph.forward_graph.replay()
            return tuple(value.clone() for value in graph.outputs)

    @staticmethod
    def backward(ctx, *gradients):
        graph = ctx.graph
        with torch.cuda.device(graph.inputs[0].device):
            graph.copy_inputs(ctx.saved_tensors)
            for target, source in zip(graph.output_gradients, gradients):
                target.zero_() if source is None else target.copy_(source)
            graph.backward_graph.replay()
            values = iter(graph.input_gradients)
            return (None, *(next(values).clone() if value.requires_grad else None for value in graph.inputs))


def prepare(module, scale, *, part="factors", start=0, end=0):
    """Return None outside the explicitly validated native-rotation scope."""
    if getattr(module, "_moe_effective_preparation", False):
        from twinquant.training.kernels.effective_preparation_graph import prepare as effective

        return effective(module, scale, part=part, start=start, end=end)
    if (not torch.is_grad_enabled() or not module.training or module.weight_coordinates != "native"
            or module.qat_arithmetic != "qdq" or module._force_identity_qdq or module.collect_branch_loss
            or module.packed_weight_bits not in (4, 8) or not module.use_learned_scales
            or any(value.requires_grad for value in (module.weight, module.L1, module.L2))
            or (scale is not None and scale.requires_grad)):
        return None
    r1, r2 = module.rotations()
    if r2 is not None or not r1.weight.requires_grad:
        return None
    inputs = [r1.weight]
    if part == "factors":
        if not all(value.requires_grad for value in (module.R.Q, module.R.A, module.R.log_alpha)):
            return None
        inputs.extend((module.L1, module.L2, module.R.Q, module.R.A, module.R.log_alpha))
        parts = ("l1r", "rtl2")
    else:
        inputs.append(module.weight)
        parts = ("e",)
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
    if any(not value.is_cuda or value.dtype != torch.float32 for value in inputs):
        return None
    stream = torch.cuda.current_stream(inputs[0].device)
    key = (part, start, end, module.rank, module.in_features, module.out_features,
           module.transpose, module.collect_factor_loss, scale is not None, tuple(semantics),
           tuple((p.device, p.shape, p.stride(), p.requires_grad) for p in inputs),
           stream.cuda_stream, torch.backends.cuda.matmul.allow_tf32,
           torch.are_deterministic_algorithms_enabled())
    graph = _GRAPHS.get(key)
    if graph is None:
        graph = _GRAPHS[key] = PreparationGraph(module, inputs, part, start, end, scale is not None)
    return _Prepare.apply(graph, *inputs)


def install(model):
    if model.config.model_type != "qwen3_moe":
        raise ValueError("Native preparation graph pilots require Qwen3 MoE")
    for layer in model.model.layers:
        for expert in layer.mlp.experts:
            for role in ("gate_proj", "up_proj", "down_proj"):
                getattr(expert, role)._moe_preparation_graph = True


def statistics():
    return {"graphs": len(_GRAPHS), "setup_seconds": sum(graph.setup_seconds for graph in _GRAPHS.values())}
