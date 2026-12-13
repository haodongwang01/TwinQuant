"""TwinQuant-only hooks around the official SGLang decode graph runner.

The initial development path accepts exact capture buckets. Other batch sizes
fall back to eager; padded replay is not silently enabled or counted as tested.
"""
from .execution import CAPTURING, DECODE_BUCKETS, decode_buckets, immutable_identity
from .metadata import BatchMetadata
from .projection import SCRATCH_LIMIT, NATIVE_WORKSPACE_RESERVE


def twinquant_model(runner):
    model = getattr(runner, 'model', None)
    config = getattr(model, 'config', None)
    from .compat import ARCHITECTURES
    return model if any(a in ARCHITECTURES.values() for a in
        (getattr(config, 'architectures', None) or ())) else None


def capture_decode(original, graph_runner, *args, **kwargs):
    model = twinquant_model(graph_runner.model_runner)
    if model is None:
        return original(graph_runner, *args, **kwargs)
    if getattr(model.config, '_twinquant_execution_profile', 'eager') == 'eager':
        raise RuntimeError('Eager TwinQuant worker cannot capture a graph')
    import torch
    torch.cuda.synchronize()
    before_allocated = torch.cuda.memory_allocated()
    before_reserved = torch.cuda.memory_reserved()
    from twinquant.kernels.workspace import IntegerWorkspace
    if getattr(model,'graph_workspace',None) is None:
        model.graph_workspace = IntegerWorkspace(SCRATCH_LIMIT-NATIVE_WORKSPACE_RESERVE)
    token = CAPTURING.set(True)
    try:
        result = original(graph_runner, *args, **kwargs)
    finally:
        CAPTURING.reset(token)
    torch.cuda.synchronize()
    # Count all retained allocations, including unrelated graph activations,
    # conservatively; reserve native integer scratch in addition to this delta.
    retained = max(0, torch.cuda.memory_allocated()-before_allocated,
                   torch.cuda.memory_reserved()-before_reserved)
    previous = getattr(model, 'graph_retained_bytes', 0)
    model.graph_retained_bytes = previous + retained
    model.graph_scratch_bound = model.graph_retained_bytes + NATIVE_WORKSPACE_RESERVE
    if model.graph_scratch_bound > SCRATCH_LIMIT:
        raise RuntimeError(f'TwinQuant graph scratch exceeds 512 MiB: {model.graph_scratch_bound}')
    model.graph_workspace.freeze()
    graph_runner._twinquant_identity = immutable_identity(model)
    return result


def can_run_decode(original, graph_runner, batch):
    model = twinquant_model(graph_runner.model_runner)
    if model is None:
        return original(graph_runner, batch)
    if immutable_identity(model) != getattr(graph_runner, '_twinquant_identity', None):
        raise RuntimeError('Worker policy changed after graph capture; rebuild the worker')
    # Do not let capture padding write into a live KV page before padding tests.
    profile = getattr(model.config, '_twinquant_execution_profile', 'eager')
    allowed = (batch.batch_size in graph_runner.capture_bs and (
        1 <= batch.batch_size <= 64 if profile == 'adaptive' else batch.batch_size in decode_buckets(profile)
    ))
    if batch.forward_mode.name != 'DECODE' or not allowed:
        model.stats.counts['graph.fallback.unqualified_batch'] += 1
        return False
    return original(graph_runner, batch)


def observe_forward(original, runner, batch, *args, **kwargs):
    model = twinquant_model(runner)
    workspace = getattr(model,'graph_workspace',None)
    if workspace is not None:
        workspace.wait()
    result = original(runner, batch, *args, **kwargs)
    if model is None or not result.can_run_graph:
        return result
    if workspace is not None:
        workspace.record_use()
    metadata = BatchMetadata.from_forward_batch(batch, batch.input_ids.shape[0])
    model.stats.record(metadata, model.policy)
    model.stats.counts['graph.decode.replays'] += 1
    model.stats.counts[f'graph.decode.bucket.{batch.batch_size}'] += 1
    return result
