"""Exact-shape CUDA replay for frozen evaluation; never changes GEMM shapes."""

from __future__ import annotations

from collections import Counter, OrderedDict
from dataclasses import dataclass
from contextlib import contextmanager
import time

import torch


@contextmanager
def fixed_causal_mask(model):
    """Keep unpadded Qwen SDPA's eager implicit-causal path during capture.

    Transformers treats CUDA capture as tracing and otherwise materializes an
    explicit mask. That changes SDPA kernel selection and BF16 rounding. The
    native Qwen mask-dictionary interface preserves the already-known eager
    decision, without patching Transformers or changing attention semantics.
    """
    config = getattr(model, "config", None)
    family = getattr(config, "model_type", None)
    if family not in ("qwen3", "llama", "qwen3_moe"):
        yield
        return
    decoder = model.model
    if (
        getattr(config, "_attn_implementation", None) != "sdpa"
        or getattr(config, "use_cache", False)
        or getattr(decoder, "has_sliding_layers", False)
        or (family == "qwen3_moe" and getattr(config, "sliding_window", None) is not None)
    ):
        raise ValueError("Graph capture requires full causal SDPA without KV cache")

    def check(_module, args, kwargs):
        if any(
            kwargs.get(k) is not None
            for k in ("attention_mask", "past_key_values", "position_ids")
        ) or kwargs.get("use_cache", False):
            raise ValueError(
                "Explicit masks, positions or KV cache require eager evaluation"
            )
        if family == "qwen3" or getattr(
            decoder, "supports_implicit_causal_mask", False
        ):
            kwargs = {**kwargs, "attention_mask": {"full_attention": None}}
        elif family == "qwen3_moe":
            # This decoder accepts a precomputed 4D mask, not Qwen3's mask
            # dictionary. An empty sentinel skips quadratic mask construction;
            # the attention hooks below restore the original implicit mask.
            value = kwargs.get("inputs_embeds")
            if value is None:
                value = kwargs.get("input_ids", args[0] if args else None)
            kwargs = {**kwargs, "attention_mask": torch.empty((1, 1, 0, 0), dtype=torch.bool, device=value.device)}
        return args, kwargs

    handles = [decoder.register_forward_pre_hook(check, with_kwargs=True)]
    if family in ("llama", "qwen3_moe"):
        # These decoders pass masks as keyword arguments.
        # Right padding cannot affect valid tokens under causal attention.
        def implicit(_module, args, kwargs):
            return args, {**kwargs, "attention_mask": None}

        for layer in decoder.layers:
            handles.append(
                layer.self_attn.register_forward_pre_hook(implicit, with_kwargs=True)
            )
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


@dataclass
class CapturedCall:
    graph: object
    inputs: torch.Tensor
    output: torch.Tensor
    reserved_bytes: int
    auxiliary: tuple = ()
    stream: object = None
    completed: object = None

    def release(self):
        # A replay or output clone can still be queued when an LRU entry leaves
        # scope. Keep its pool, tensors and capture stream alive until then.
        torch.cuda.synchronize(self.inputs.device)
        self.graph.reset()


def graph_pool_nbytes(graph, device):
    """Account for a graph pool without PyTorch's unsafe pool-filtered snapshot.

    torch 2.10's memory_snapshot(pool) can segfault after repeated capture and
    pool disposal. The unfiltered snapshot followed by a Python filter avoids
    that allocator path while counting inactive reserved segments accurately.
    """
    pool = tuple(graph.pool())
    index = torch.device(device).index
    return sum(
        segment["total_size"]
        for segment in torch.cuda.memory_snapshot()
        if segment["device"] == index
        and tuple(segment.get("segment_pool_id", (0, 0))) == pool
    )


class ExactGraph:
    """Wrap a tensor-returning frozen model call with exact CUDA replay.

    Each shape is warmed eagerly before capture and checked against its eager
    output. Returned outputs own storage: later replay cannot overwrite a
    caller's result. CPU, multi-device and unsupported calls stay eager.
    """

    def __init__(
        self,
        model,
        call,
        *,
        max_graphs=8,
        max_bytes=16 * 1024**3,
        min_calls=3,
        headroom_bytes=16 * 1024**3,
        input_ndim=2,
        capture_context=None,
    ):
        self.model, self.call = model, call
        self.max_graphs, self.max_bytes = max_graphs, max_bytes
        self.min_calls, self.headroom_bytes = min_calls, headroom_bytes
        self.input_ndim = input_ndim
        self.capture_context = capture_context or (lambda: fixed_causal_mask(model))
        self.graphs = OrderedDict()
        self.seen, self.rejected, self.counts = Counter(), {}, Counter()
        self.state = None
        self.capture_seconds = 0.0
        self.planned_lengths = None
        self.planned_shapes = None
        self.projections = [
            m for m in model.modules() if getattr(m, "integer_backend", False)
        ]

    def _state(self):
        # Walk registered tensors once. Recursive parameters()/buffers() calls
        # rebuild names and duplicate traversals for every routed expert.
        modules, seen, pending = [], set(), [self.model]
        while pending:
            module = pending.pop()
            if module is None or id(module) in seen:
                continue
            seen.add(id(module))
            modules.append(module)
            pending.extend(module._modules.values())
        tensors = [
            value for module in modules
            for value in (*module._parameters.values(), *module._buffers.values())
            if value is not None
        ]
        # SequenceAttention intercepts tensor property getters as well as SDPA.
        # These metadata reads do not perform attention or tensor arithmetic.
        with torch._C.DisableTorchFunction():
            if tensors:
                from twinquant.kernels.runtime import tensor_signature

                parameters, flags = tensor_signature(tensors, allow_unsupported=True)
            else:
                parameters, flags = b"", 0
        # Tensor metadata alone cannot distinguish parameterless replacements,
        # shared-child aliases, renamed slots or a child entering training mode.
        # Do not guard bound-forward identities: SequenceLinears installs fresh
        # equivalent wrappers for each request, with semantics in graph_key.
        module_state = tuple(
            (id(m), m.training,
             tuple((name, id(child)) for name, child in m._modules.items()),
             tuple(m._parameters), tuple(m._buffers),
             m.__dict__.get("variance_epsilon"))
            for m in modules
        )
        if any(m.training for m in modules):
            flags |= 16
        hooks = tuple(
            (id(m), tuple((key, id(hook)) for key, hook in m._forward_pre_hooks.items()),
             tuple((key, id(hook)) for key, hook in m._forward_hooks.items()),
             tuple(m._forward_pre_hooks_with_kwargs), tuple(m._forward_hooks_with_kwargs),
             tuple(m._forward_hooks_always_called))
            for m in modules if m._forward_pre_hooks or m._forward_hooks
        )
        self.projections = [m for m in modules if getattr(m, "integer_backend", False)]
        projections = tuple(
            (
                id(m),
                m.training,
                tuple(m.specification().items()),
            )
            for m in self.projections
        )
        config = getattr(self.model, "config", None)
        return (
            parameters,
            projections,
            module_state,
            hooks,
            self.model.training,
            getattr(config, "use_cache", None),
            getattr(config, "_attn_implementation", None),
            torch.are_deterministic_algorithms_enabled(),
            torch.backends.cuda.matmul.allow_tf32,
            flags,
        )

    def clear(self):
        for entry in self.graphs.values():
            entry.release()
        self.graphs.clear()
        self.seen.clear()
        self.rejected.clear()
        self.state = None

    def _evict(self):
        _, entry = self.graphs.popitem(last=False)
        entry.release()
        self.counts["evictions"] += 1

    def stats(self):
        return {
            **dict(self.counts),
            "capture_seconds": self.capture_seconds,
            "cached_shapes": len(self.graphs),
            "cache_bytes": sum(g.reserved_bytes for g in self.graphs.values()),
            "rejected_shapes": {str(k): v for k, v in self.rejected.items()},
            "max_graphs": self.max_graphs,
            "max_bytes": self.max_bytes,
        }

    def _eager(self, inputs, kwargs, auxiliary=()):
        self.counts["eager_calls"] += 1
        return self.call(inputs, *auxiliary, **kwargs)

    def _capture(self, inputs, kwargs, expected, auxiliary=()):
        device = inputs.device
        while len(self.graphs) >= self.max_graphs:
            self._evict()
        free, _ = torch.cuda.mem_get_info(device)
        if free < self.headroom_bytes:
            raise MemoryError(
                f"GPU headroom below {self.headroom_bytes / 1024**3:g} GiB"
            )
        static = torch.empty_like(inputs)
        static.copy_(inputs)
        extra = tuple(value.clone() for value in auxiliary)
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        graph = None
        try:
            with torch.cuda.device(device), self.capture_context():
                with torch.cuda.stream(stream):
                    for _ in range(2):
                        self.call(static, *extra, **kwargs)
                torch.cuda.current_stream(device).wait_stream(stream)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    output = self.call(static, *extra, **kwargs)
            graph.replay()
            if not torch.equal(output, expected):
                raise ValueError("Captured output differs from cached eager output")
            # Reserved deltas miss pools reused after an earlier graph dies.
            used = graph_pool_nbytes(graph, device)
            used += sum(
                ((value.numel() * value.element_size() + 511) // 512) * 512
                for value in (static, *extra)
            )
            if used > self.max_bytes:
                raise MemoryError(
                    f"Single graph needs {used} bytes, exceeding cache limit {self.max_bytes}"
                )
        except BaseException:
            torch.cuda.synchronize(device)
            if graph is not None:
                graph.reset()
            raise
        while (
            self.graphs
            and used + sum(g.reserved_bytes for g in self.graphs.values())
            > self.max_bytes
        ):
            self._evict()
        completed = torch.cuda.Event()
        completed.record(torch.cuda.current_stream(device))
        return CapturedCall(graph, static, output, used, extra, stream, completed)

    def __call__(self, inputs, *, graph_inputs=(), graph_key=(), **kwargs):
        self.counts["calls"] += 1
        unsupported = (
            inputs.device.type != "cuda"
            or inputs.ndim != self.input_ndim
            or any(value.device != inputs.device for value in graph_inputs)
            or any(value is not None for value in kwargs.values())
            or torch.is_grad_enabled()
            or torch.is_autocast_enabled("cuda")
            or self.model.training
        )
        if unsupported or not self.max_graphs or not self.max_bytes:
            self.counts["unsupported_calls"] += 1
            self.clear()
            return self._eager(inputs, kwargs, graph_inputs)
        key = (
            tuple(inputs.shape),
            tuple(inputs.stride()),
            str(inputs.dtype),
            str(inputs.device),
            tuple(sorted(kwargs)),
            tuple(
                (tuple(value.shape), tuple(value.stride()), value.dtype)
                for value in graph_inputs
            ),
            graph_key,
        )
        self.seen[key] += 1

        def worthwhile():
            return (
                self.planned_shapes.get((tuple(inputs.shape), graph_key), 0) >= self.min_calls
                if self.planned_shapes is not None
                else self.planned_lengths.get(inputs.shape[1], 0) >= 12
                if self.planned_lengths is not None
                else self.seen[key] >= self.min_calls
            )

        # A rare shape only executes eager operators, so it cannot consume a
        # stale graph. Check mutations before every actual capture or replay.
        if key not in self.graphs and key not in self.rejected and not worthwhile():
            self.counts["rare_shape_calls"] += 1
            return self._eager(inputs, kwargs, graph_inputs)
        state = self._state()
        if (
            state[-1]
            or any(m.training for m in self.projections)
        ):
            self.counts["unsupported_calls"] += 1
            self.clear()
            return self._eager(inputs, kwargs, graph_inputs)
        if self.state is not None and state != self.state:
            self.clear()
            self.seen[key] = 1
            self.counts["invalidations"] += 1
        self.state = state
        if key in self.graphs:
            entry = self.graphs[key]
            self.graphs.move_to_end(key)
            torch.cuda.current_stream(inputs.device).wait_event(entry.completed)
            entry.inputs.copy_(inputs)
            for target, value in zip(entry.auxiliary, graph_inputs, strict=True):
                target.copy_(value)
            entry.graph.replay()
            self.counts["replays"] += 1
            result = entry.output.clone()
            entry.completed.record(torch.cuda.current_stream(inputs.device))
            return result
        expected = self._eager(inputs, kwargs, graph_inputs)
        # Cache materialization in the first eager call must not invalidate its
        # own graph on the next request.
        self.state = self._state()
        if self.state[-1]:
            self.counts["unsupported_calls"] += 1
            self.clear()
            return expected
        if key in self.rejected or not worthwhile():
            self.counts["rare_shape_calls"] += 1
            return expected
        started = time.perf_counter()
        try:
            self.graphs[key] = self._capture(inputs, kwargs, expected, graph_inputs)
            self.counts["captures"] += 1
        except (RuntimeError, ValueError, MemoryError) as error:
            self.rejected[key] = f"{type(error).__name__}: {error}"[:300]
            self.counts["capture_failures"] += 1
        finally:
            self.capture_seconds += time.perf_counter() - started
        return expected


def plan_graph_requests(lm, graph):
    """Count actual unpadded batch-one shapes before scoring, without reordering.

    HFLM already sorts by length and reuses identical context+continuation[:-1]
    logits. Counting that same grouping avoids capturing a shape at its last
    occurrence. Capturing requires at least twelve calls to amortize startup.
    """
    original = lm._loglikelihood_tokens

    def score(requests, *args, **kwargs):
        contexts = [r[-2] + r[-1][:-1] for r in requests]
        if lm.backend == "causal" and lm.logits_cache:
            contexts = set(map(tuple, contexts))
        graph.planned_lengths = Counter(
            min(lm.max_length, len(tokens)) for tokens in contexts
        )
        try:
            return original(requests, *args, **kwargs)
        finally:
            graph.planned_lengths = None

    lm._loglikelihood_tokens = score
    return original


class ForwardTimer:
    """Collect CUDA event timings without synchronizing on every model call."""

    def __init__(self):
        self.calls = 0
        self.submission_seconds = self.cuda_seconds = 0.0
        self.pending = []

    def drain(self):
        waiting = []
        for start, end in self.pending:
            if end.query():
                self.cuda_seconds += start.elapsed_time(end) / 1000
            else:
                waiting.append((start, end))
        self.pending = waiting

    def run(self, call, inputs, **kwargs):
        self.drain()
        start = end = None
        if inputs.device.type == "cuda":
            start, end = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            start.record(torch.cuda.current_stream(inputs.device))
        begun = time.perf_counter()
        try:
            return call(inputs, **kwargs)
        finally:
            self.calls += 1
            self.submission_seconds += time.perf_counter() - begun
            if end is not None:
                end.record(torch.cuda.current_stream(inputs.device))
                self.pending.append((start, end))

    def stats(self):
        self.drain()
        return {
            "forward_calls": self.calls,
            "forward_submission_seconds": self.submission_seconds,
            "forward_cuda_seconds": self.cuda_seconds,
        }
