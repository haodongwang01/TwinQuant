"""Bounded graphs for native expert SGDG products; optimizer state stays outside."""

import time

import torch

from twinquant.training.moe.rotation import stiefel_update


class _Update:
    def __init__(self, inputs, momentum):
        began = time.perf_counter()
        self.inputs = tuple(torch.empty_strided(value.shape, value.stride(), device=value.device,
                                                dtype=value.dtype) for value in inputs)
        self.rate = torch.empty((), device=inputs[0].device, dtype=inputs[0].dtype)
        self.graph = torch.cuda.CUDAGraph()
        device = inputs[0].device
        current, stream = torch.cuda.current_stream(device), torch.cuda.Stream(device=device)
        stream.wait_stream(current)
        with torch.cuda.device(device), torch.cuda.stream(stream), torch.no_grad():
            for _ in range(3):
                self.copy(inputs, 1e-4)
                stiefel_update(*self.inputs, momentum, self.rate)
            self.copy(inputs, 1e-4)
            with torch.cuda.graph(self.graph, stream=stream):
                self.outputs = stiefel_update(*self.inputs, momentum, self.rate)
        current.wait_stream(stream)
        stream.synchronize()
        self.setup_seconds = time.perf_counter() - began

    def copy(self, inputs, rate):
        for target, value in zip(self.inputs, inputs):
            target.copy_(value)
        self.rate.fill_(rate)


_GRAPHS = {}
_CAPACITY = 32


@torch.no_grad()
def update(unity, gradient, velocity, momentum, rate):
    inputs = unity, gradient, velocity
    stream = torch.cuda.current_stream(unity.device)
    key = (tuple((value.device, value.dtype, value.shape, value.stride()) for value in inputs),
           momentum, stream.cuda_stream, torch.backends.cuda.matmul.allow_tf32,
           torch.are_deterministic_algorithms_enabled())
    with torch.cuda.device(unity.device):
        graph = _GRAPHS.get(key)
        if graph is None:
            if len(_GRAPHS) >= _CAPACITY:
                return stiefel_update(unity, gradient, velocity, momentum, rate)
            graph = _GRAPHS[key] = _Update(inputs, momentum)
        graph.copy(inputs, rate)
        graph.graph.replay()
        # The caller copies both results to its state before the next replay.
        return graph.outputs


def statistics():
    return {"graphs": len(_GRAPHS), "setup_seconds": sum(graph.setup_seconds for graph in _GRAPHS.values())}
