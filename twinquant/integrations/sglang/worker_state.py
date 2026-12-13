"""Read-only model statistics on SGLang's existing worker-state endpoint."""
from copy import deepcopy
import sys


def include_worker_state(original, scheduler, request):
    result = original(scheduler, request)
    runner = getattr(getattr(scheduler, "tp_worker", None), "model_runner", None)
    config = getattr(getattr(runner, "model_config", None), "hf_config", None)
    from .compat import ARCHITECTURES, runtime_dependencies
    if not any(name in ARCHITECTURES.values()
               for name in (getattr(config, "architectures", None) or ())):
        return result
    model = runner.model
    backend = runner.attn_backend
    from .attention_identity import backend_identity
    identity = backend_identity(backend)
    record = dict(
        plugin_loaded=True,
        environment_prefix=sys.prefix,
        runtime_dependencies=runtime_dependencies(),
        manifest_sha256=getattr(config, "_twinquant_manifest_sha256", None),
        config_sha256=getattr(config, "_twinquant_config_sha256", None),
        attention_identity=identity,
        attention_backends=dict(
            prefill=getattr(runner, "prefill_attention_backend_str", None),
            decode=getattr(runner, "decode_attention_backend_str", None),
        ),
        execution_profile=getattr(config, "_twinquant_execution_profile", "eager"),
        development=getattr(config, "_twinquant_development", False),
        execution_contract=getattr(config, "_twinquant_execution_contract", None),
        r1_fusion=getattr(getattr(model, "model", None), "r1_identity", None),
        kernel_policy=getattr(config, "_twinquant_kernel_policy", "strict"),
        dispatch=model.twinquant_dispatch_stats(),
    )
    result.internal_state = dict(result.internal_state, twinquant=deepcopy(record))
    return result
