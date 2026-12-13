"""Offline engine and server configuration using the unmodified SGLang runtime."""
import json
import os
from pathlib import Path
import warnings

from .checkpoint import Checkpoint
from .compat import MODEL_PACKAGE, check_device, check_runtime

_STAGE_A = {
    "tp_size": 1, "pp_size": 1, "dp_size": 1,
    "cuda_graph_backend_decode": "disabled", "cuda_graph_backend_prefill": "disabled",
    "disable_radix_cache": True, "disable_overlap_schedule": True,
    "chunked_prefill_size": -1, "enable_mixed_chunk": False,
    "kv_cache_dtype": "auto", "load_format": "auto", "trust_remote_code": False,
}
_OPTIONS = {
    "host", "port", "log_level", "mem_fraction_static", "max_total_tokens",
    "max_running_requests", "context_length", "random_seed", "base_gpu_id",
    "skip_tokenizer_init", "tokenizer_path", "served_model_name", "api_key", "stream_interval",
}


def engine_options(model_path, *, kernel_policy="strict", attention_backend=None,
                   attention_profile=None, prefill_attention_backend=None,
                   decode_attention_backend=None, r1_fusion="auto",
                   attention_split_policy=None, scoring=None,
                   execution_profile="eager", _development=False, **options):
    from .execution import profile_options
    development = bool(_development)
    profile = profile_options(execution_profile, development=development)
    constraints = dict(_STAGE_A, **profile)
    if kernel_policy not in ("strict", "int8_fast"):
        raise ValueError("kernel_policy must be strict or int8_fast")
    backends = (attention_backend, prefill_attention_backend, decode_attention_backend)
    if any(value not in (None, "flashinfer", "fa3") for value in backends):
        raise ValueError("Only official FlashInfer and FA3 are supported")
    attention_profile = attention_profile or "upstream"
    if attention_profile not in ("g95", "upstream"):
        raise ValueError("Unknown attention profile")
    if attention_profile == "g95" or attention_split_policy in ("g95", "g95_exact"):
        attention_backend = attention_backend or "fa3"
        if any(value not in (None, "fa3") for value in
               (attention_backend, prefill_attention_backend, decode_attention_backend)):
            raise ValueError("g95 attention compatibility requires FA3 in both phases")
    attention_split_policy = attention_split_policy or ("g95_exact" if attention_profile == "g95" else "auto")
    if attention_split_policy not in ("auto", "g95", "g95_exact"):
        raise ValueError("Unknown attention split policy")
    if scoring is not None:
        if "directory" not in scoring or set(scoring) - {"directory"}:
            raise ValueError("Scoring requires only a private existing directory")
        directory = Path(scoring["directory"]).resolve(strict=True)
        if not directory.is_dir():
            raise ValueError("Scoring requires a private existing directory")
        scoring = {"directory": str(directory)}
    if (development and execution_profile == "service") or execution_profile == "adaptive":
        for key in ("chunked_prefill_size", "disable_overlap_schedule", "disable_radix_cache", "enable_mixed_chunk"):
            if key in options:
                constraints[key] = options[key]
        if execution_profile == "service" and constraints["chunked_prefill_size"] not in (1024, 2048, 4096):
            raise ValueError("Service development chunks must be 1024/2048/4096")
    if scoring is not None and not constraints["disable_radix_cache"]:
        raise ValueError("Full-vocabulary scoring requires prefix reuse disabled to cover every target")
    unsupported = set(options) - _OPTIONS - set(constraints)
    if unsupported:
        raise ValueError(f"Unsupported stage-A SGLang options: {sorted(unsupported)}")
    for key, value in constraints.items():
        if key in options and options[key] != value:
            raise ValueError(f"Stage A requires {key}={value!r}; later-stage acceptance is pending")
    checkpoint = Checkpoint(model_path)
    if kernel_policy == "int8_fast":
        warnings.warn("SGLang stage A records int8_fast but uses strict kernels until fusion acceptance",
                      RuntimeWarning, stacklevel=2)
    from .r1_fusion import qualification_context, resolve
    context = qualification_context(
        checkpoint,
        execution_profile=execution_profile,
        kernel_policy=kernel_policy,
        attention_profile=attention_profile,
        attention_split_policy=attention_split_policy,
        attention_backend=attention_backend,
        prefill_attention_backend=prefill_attention_backend,
        decode_attention_backend=decode_attention_backend,
    )
    foldable_r1 = (checkpoint.config.get("model_type") == "qwen3"
                   and not checkpoint.config.get("tie_word_embeddings", False))
    r1_selection = resolve(r1_fusion, context, development=development, foldable=foldable_r1)
    overrides = {
        "_twinquant_r1_fusion": r1_selection,
        "architectures": [checkpoint.architecture],
        "_twinquant_checkpoint": str(checkpoint.path),
        "_twinquant_manifest_sha256": checkpoint.manifest_hash,
        "_twinquant_config_sha256": checkpoint.config_hash,
        "_twinquant_kernel_policy": kernel_policy,
        "_twinquant_execution_profile": execution_profile,
        "_twinquant_development": development,
        "_twinquant_attention_profile": attention_profile,
        "_twinquant_attention_backend": attention_backend,
        "_twinquant_prefill_attention_backend": prefill_attention_backend,
        "_twinquant_decode_attention_backend": decode_attention_backend,
        "_twinquant_execution_contract": "g95_sdpa_v1" if attention_profile == "g95" else "sglang_e2e_v2",
        "_twinquant_attention_split_policy": attention_split_policy,
    }
    if scoring is not None:
        overrides["_twinquant_scoring"] = scoring
    return {
        **options,
        **constraints,
        "model_path": str(checkpoint.path),
        "dtype": checkpoint.manifest["dtype"],
        "attention_backend": attention_backend,
        "prefill_attention_backend": prefill_attention_backend,
        "decode_attention_backend": decode_attention_backend,
        "json_model_override_args": json.dumps(overrides, sort_keys=True),
    }


def enable():
    from .numerics import prepare_environment
    prepare_environment()
    check_runtime()
    previous = os.environ.get("SGLANG_EXTERNAL_MODEL_PACKAGE")
    if previous and previous != MODEL_PACKAGE:
        raise RuntimeError("SGLANG_EXTERNAL_MODEL_PACKAGE already selects another package")
    from importlib.metadata import entry_points
    if not any(ep.value == "twinquant.integrations.sglang.plugin:register"
               for ep in entry_points(group="sglang.srt.plugins")):
        raise RuntimeError("Install pip install --no-deps -e environments/sglang in the SGLang environment")
    whitelist = os.environ.get("SGLANG_PLUGINS")
    if whitelist and "twinquant" not in {x.strip() for x in whitelist.split(",")}:
        raise RuntimeError("SGLANG_PLUGINS excludes twinquant")
    os.environ["SGLANG_EXTERNAL_MODEL_PACKAGE"] = MODEL_PACKAGE
    os.environ.setdefault(
        "TWINQUANT_EXTENSION_CACHE",
        str(Path(__file__).resolve().parents[3] / ".cache" / "sglang_extensions"),
    )
    from sglang.srt.plugins import load_plugins
    load_plugins()


def create_engine(model_path, *, kernel_policy="strict", attention_backend=None,
                  attention_profile=None, prefill_attention_backend=None,
                  decode_attention_backend=None, r1_fusion="auto",
                  attention_split_policy=None, scoring=None,
                  execution_profile="eager", _development=False, **options):
    """Create a SGLang Engine; call engine.shutdown() when finished."""
    settings = engine_options(
        model_path,
        kernel_policy=kernel_policy,
        attention_backend=attention_backend,
        attention_profile=attention_profile,
        r1_fusion=r1_fusion,
        attention_split_policy=attention_split_policy,
        prefill_attention_backend=prefill_attention_backend,
        decode_attention_backend=decode_attention_backend,
        scoring=scoring,
        execution_profile=execution_profile,
        _development=_development,
        **options,
    )
    check_runtime()
    check_device(f"cuda:{settings.get('base_gpu_id', 0)}")
    enable()
    import sglang
    return sglang.Engine(**settings)
