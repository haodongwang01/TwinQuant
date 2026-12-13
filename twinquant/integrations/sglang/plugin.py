"""The general plugin affects only explicitly configured TwinQuant models."""
import json
import os
from pathlib import Path
import sys

_registered = False


def _ensure_model_package(*, strict=False):
    from .compat import MODEL_PACKAGE
    previous = os.environ.get("SGLANG_EXTERNAL_MODEL_PACKAGE")
    if previous and previous != MODEL_PACKAGE:
        if strict:
            raise RuntimeError("SGLANG_EXTERNAL_MODEL_PACKAGE already selects another package")
        return
    os.environ["SGLANG_EXTERNAL_MODEL_PACKAGE"] = MODEL_PACKAGE
    registry_mod = sys.modules.get("sglang.srt.models.registry")
    if registry_mod is not None:
        registry_mod.ModelRegistry.models.update(
            registry_mod.import_model_classes(MODEL_PACKAGE, strict=strict)
        )


def prepare_server_args(original, server_args, *args, **kwargs):
    if getattr(server_args, "_resolution_finished", False) or getattr(server_args, "_resolution_failed", False):
        return original(server_args, *args, **kwargs)
    model_path = getattr(server_args, "model_path", None)
    if not model_path or str(model_path).lower() in ("none", "dummy"):
        return original(server_args, *args, **kwargs)
    candidate = Path(str(model_path)).expanduser()
    if not (candidate.is_dir() and (candidate / "twinquant.json").is_file()):
        return original(server_args, *args, **kwargs)

    from .compat import check_device
    from .engine import engine_options
    from .numerics import prepare_environment

    prepare_environment()
    os.environ.setdefault(
        "TWINQUANT_EXTENSION_CACHE",
        str(Path(__file__).resolve().parents[3] / ".cache" / "sglang_extensions"),
    )
    _ensure_model_package(strict=True)
    import torch
    if torch.cuda.is_available() and getattr(server_args, "device", "cuda") in (None, "cuda"):
        check_device(f"cuda:{getattr(server_args, 'base_gpu_id', 0) or 0}")

    raw_overrides = getattr(server_args, "json_model_override_args", "{}") or "{}"
    user_overrides = json.loads(raw_overrides) if isinstance(raw_overrides, str) else dict(raw_overrides)
    if not isinstance(user_overrides, dict):
        raise ValueError("json_model_override_args must decode to a JSON object")
    if "_twinquant_checkpoint" in user_overrides:
        return original(server_args, *args, **kwargs)

    for key in user_overrides:
        if key == "architectures" or key.startswith("_twinquant_"):
            raise ValueError(f"Reserved TwinQuant override field: {key}")
    for field_name in ("tp_size", "pp_size", "dp_size"):
        if getattr(server_args, field_name, 1) not in (None, 1):
            raise ValueError(f"TwinQuant requires {field_name}=1")
    if getattr(server_args, "quantization", None) is not None:
        raise ValueError("TwinQuant does not support SGLang requantization")
    load_format = getattr(server_args, "load_format", "auto")
    if getattr(load_format, "value", load_format) not in ("auto", "safetensors"):
        raise ValueError("TwinQuant supports only local auto/safetensors manifest loading")
    if getattr(server_args, "trust_remote_code", False):
        raise ValueError("TwinQuant requires trust_remote_code=False")

    graph_disabled = (
        bool(getattr(server_args, "disable_cuda_graph", False))
        or bool(getattr(server_args, "disable_decode_cuda_graph", False))
        or getattr(server_args, "cuda_graph_backend_decode", None) == "disabled"
    )
    profile = os.environ.get("TWINQUANT_EXECUTION_PROFILE", "eager" if graph_disabled else "adaptive")
    if profile != "eager" and graph_disabled:
        raise ValueError("Selected TwinQuant execution profile requires decode CUDA Graph")

    passthrough = {}
    if getattr(server_args, "chunked_prefill_size", None) is not None:
        passthrough["chunked_prefill_size"] = server_args.chunked_prefill_size
    development = os.environ.get("TWINQUANT_DEVELOPMENT", "").lower() in ("1", "true", "yes")
    settings = engine_options(
        candidate,
        execution_profile=profile,
        r1_fusion=os.environ.get("TWINQUANT_R1_FUSION", "auto"),
        kernel_policy=os.environ.get("TWINQUANT_KERNEL_POLICY", "strict"),
        attention_backend=getattr(server_args, "attention_backend", None),
        prefill_attention_backend=getattr(server_args, "prefill_attention_backend", None),
        decode_attention_backend=getattr(server_args, "decode_attention_backend", None),
        _development=development,
        **passthrough,
    )
    requested_dtype = getattr(server_args, "dtype", "auto")
    if requested_dtype not in (None, "auto", settings["dtype"]):
        raise ValueError(f"TwinQuant checkpoint requires dtype={settings['dtype']!r}")
    kv_dtype = getattr(server_args, "kv_cache_dtype", "auto")
    if kv_dtype not in (None, "auto", settings["dtype"]):
        raise ValueError("TwinQuant requires kv_cache_dtype='auto' or checkpoint dtype")

    merged_overrides = {**user_overrides, **json.loads(settings["json_model_override_args"])}
    user_bs = getattr(server_args, "cuda_graph_bs_decode", None)
    user_max_bs = getattr(server_args, "cuda_graph_max_bs_decode", None)
    for key in (
        "model_path",
        "dtype",
        "disable_radix_cache",
        "disable_overlap_schedule",
        "chunked_prefill_size",
        "enable_mixed_chunk",
        "cuda_graph_backend_decode",
        "cuda_graph_backend_prefill",
    ):
        if hasattr(server_args, key) and key in settings:
            setattr(server_args, key, settings[key])
    if settings["cuda_graph_backend_decode"] != "disabled":
        if hasattr(server_args, "disable_cuda_graph"):
            server_args.disable_cuda_graph = False
        if hasattr(server_args, "disable_decode_cuda_graph"):
            server_args.disable_decode_cuda_graph = False
        if hasattr(server_args, "cuda_graph_bs_decode"):
            if user_bs is not None and profile == "adaptive":
                if any(type(b) is not int or not 1 <= b <= 64 for b in user_bs):
                    raise ValueError("Adaptive decode CUDA Graph buckets must be ints in [1, 64]")
                server_args.cuda_graph_bs_decode = list(user_bs)
            elif "cuda_graph_bs_decode" in settings:
                server_args.cuda_graph_bs_decode = list(settings["cuda_graph_bs_decode"])
        if hasattr(server_args, "cuda_graph_max_bs_decode"):
            if user_max_bs is not None and profile == "adaptive":
                if type(user_max_bs) is not int or not 1 <= user_max_bs <= 64:
                    raise ValueError("Adaptive decode CUDA Graph max_bs must be in [1, 64]")
                server_args.cuda_graph_max_bs_decode = user_max_bs
            elif "cuda_graph_max_bs_decode" in settings:
                server_args.cuda_graph_max_bs_decode = settings["cuda_graph_max_bs_decode"]
    server_args.json_model_override_args = json.dumps(merged_overrides, sort_keys=True)
    return original(server_args, *args, **kwargs)


def select_loader(original, load_config, model_config=None):
    from .compat import ARCHITECTURES
    architectures = getattr(getattr(model_config, "hf_config", None), "architectures", ()) or ()
    if not any(name in ARCHITECTURES.values() for name in architectures):
        return original(load_config, model_config)
    from .loader import TwinQuantModelLoader
    # Disallow dummy, remote and hot-swap loaders bypassing manifest validation.
    value = getattr(load_config.load_format, "value", load_config.load_format)
    if value not in ("auto", "safetensors"):
        raise ValueError("TwinQuant supports only local auto/safetensors manifest loading")
    if getattr(model_config, "quantization", None) is not None:
        raise ValueError("TwinQuant does not support SGLang requantization")
    return TwinQuantModelLoader(load_config)


def register():
    global _registered
    if _registered:
        return
    from .compat import check_runtime
    check_runtime()
    _ensure_model_package(strict=False)
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    HookRegistry.register(
        "sglang.srt.server_args.ServerArgs.resolve_once",
        prepare_server_args,
        HookType.AROUND,
    )
    HookRegistry.register("sglang.srt.model_loader.loader.get_model_loader",
                          select_loader, HookType.AROUND)
    from .worker_state import include_worker_state
    HookRegistry.register(
        "sglang.srt.managers.scheduler.Scheduler.get_internal_state",
        include_worker_state, HookType.AROUND)
    from .graph import capture_decode, can_run_decode, observe_forward
    HookRegistry.register('sglang.srt.model_executor.runner.decode_cuda_graph_runner.DecodeCudaGraphRunner.capture',
                          capture_decode, HookType.AROUND)
    HookRegistry.register('sglang.srt.model_executor.runner.decode_cuda_graph_runner.DecodeCudaGraphRunner.can_run_graph',
                          can_run_decode, HookType.AROUND)
    HookRegistry.register('sglang.srt.model_executor.model_runner.ModelRunner.forward',
                          observe_forward, HookType.AROUND)
    _registered = True
