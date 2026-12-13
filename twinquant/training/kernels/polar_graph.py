"""Pilot-only reusable CUDA Graphs for the unchanged rank-64 polar algebra."""

import time

import torch

from twinquant.training.rotations.algebra import PolarRotateModule


class PolarGraph:
    """Each backward recomputes from saved inputs; outstanding calls never alias."""

    def __init__(self, inputs, inverse):
        began = time.perf_counter()
        device = inputs[0].device
        self.owner = PolarRotateModule(inputs[0].shape[0], dtype=torch.float32, device=device)
        self.inputs = (self.owner.Q, self.owner.A, self.owner.log_alpha)
        self.inverse = inverse
        self.forward_graph, self.backward_graph = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        current = torch.cuda.current_stream(device)
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(current)
        with (torch.cuda.device(device), torch.cuda.stream(stream), torch.enable_grad(),
              torch.autograd.graph.saved_tensors_hooks(lambda value: value.detach(), lambda value: value)):
            self.copy_inputs(inputs)
            values = self.evaluate()
            self.output_gradients = tuple(torch.ones_like(value) for value in values)
            for _ in range(3):
                values = self.evaluate()
                torch.autograd.grad(values, self.inputs, self.output_gradients)
            del values
            with torch.no_grad(), torch.cuda.graph(self.forward_graph, stream=stream):
                self.outputs = self.evaluate()
            with torch.cuda.graph(self.backward_graph, stream=stream):
                values = self.evaluate()
                self.input_gradients = torch.autograd.grad(values, self.inputs, self.output_gradients)
            del values
        current.wait_stream(stream)
        stream.synchronize()
        self.setup_seconds = time.perf_counter() - began

    def evaluate(self):
        value = self.owner.R()
        return (value, self.owner.R_inv()) if self.inverse else (value,)

    @torch.no_grad()
    def copy_inputs(self, inputs):
        for target, source in zip(self.inputs, inputs):
            target.copy_(source)


_GRAPHS = {}


class _Polar(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, a, alpha, inverse):
        inputs = (q, a, alpha)
        stream = torch.cuda.current_stream(q.device)
        key = (q.device, q.shape[0], inverse, stream.cuda_stream,
               torch.backends.cuda.matmul.allow_tf32, torch.are_deterministic_algorithms_enabled())
        graph = _GRAPHS.get(key)
        if graph is None:
            graph = _GRAPHS[key] = PolarGraph(inputs, inverse)
        ctx.graph = graph
        ctx.save_for_backward(*inputs)
        with torch.cuda.device(q.device):
            graph.copy_inputs(inputs)
            graph.forward_graph.replay()
            # A shared replay surface is overwritten by the next expert. Preserve
            # every outstanding result and recompute its backward from real inputs.
            return tuple(value.clone() for value in graph.outputs)

    @staticmethod
    def backward(ctx, *gradients):
        graph = ctx.graph
        with torch.cuda.device(graph.inputs[0].device):
            graph.copy_inputs(ctx.saved_tensors)
            for target, source in zip(graph.output_gradients, gradients):
                target.zero_() if source is None else target.copy_(source)
            graph.backward_graph.replay()
            return (*(value.clone() if needed else None
                      for value, needed in zip(graph.input_gradients, ctx.needs_input_grad)), None)


def polar(module, *, inverse=False):
    inputs = (module.Q, module.A, module.log_alpha)
    if any(not value.is_cuda or value.dtype != torch.float32 or not value.is_contiguous() for value in inputs):
        return None
    return _Polar.apply(*inputs, inverse)


def statistics():
    return {"graphs": len(_GRAPHS), "setup_seconds": sum(value.setup_seconds for value in _GRAPHS.values())}


def install(model):
    from twinquant.training.modeling import iter_linears

    if model.config.model_type != "qwen3_moe":
        raise ValueError("Polar graph pilots are isolated to Qwen3 MoE")
    for _, module in iter_linears(model):
        module._moe_polar_graph = module.R._moe_polar_graph = True


def warm(model):
    from twinquant.training.modeling import iter_linears

    seen = set()
    for _, module in iter_linears(model):
        key = (module.R.Q.device, module.rank)
        if key not in seen:
            seen.add(key)
            with torch.no_grad():
                polar(module.R)
                polar(module.R, inverse=True)
