"""Worker-local arithmetic contract; independent of SGLang batch determinism."""
import os

_contract = "sglang_e2e_v2"


def _configure_jit_toolchain(cache_base):
    import sys
    from pathlib import Path
    from twinquant.kernels.build_cache import _cuda_link_flags, resolve_cuda_home

    for bin_dir in (str(Path(sys.prefix) / "bin"), str(Path(sys.executable).parent)):
        if Path(bin_dir).is_dir() and bin_dir not in os.environ.get("PATH", "").split(os.pathsep):
            os.environ["PATH"] = f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}"
    cuda_home = resolve_cuda_home()
    if cuda_home is None or not Path(cuda_home).is_dir():
        return
    os.environ.setdefault("FLASHINFER_NVCC_THREADS", "8")
    os.environ.setdefault("NVCC_PREPEND_FLAGS", "-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK")
    os.environ.setdefault("FLASHINFER_EXTRA_CFLAGS", "-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK")
    os.environ.setdefault("FLASHINFER_EXTRA_CUDAFLAGS", "-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK")
    shim_dir = Path(cache_base) / "cuda_lib_shim"
    try:
        shim_dir.mkdir(parents=True, exist_ok=True)
        flags = _cuda_link_flags(cuda_home, shim_dir)
    except OSError:
        flags = []
    lib_dirs = [str(shim_dir), str(Path(cuda_home) / "lib"), str(Path(cuda_home) / "lib64")]
    for extra_lib in (Path("/usr/lib/x86_64-linux-gnu"), Path("/usr/local/cuda/lib64/stubs")):
        if extra_lib.is_dir():
            flags.append(f"-L{extra_lib}")
            lib_dirs.append(str(extra_lib))
    existing_lib_path = [p for p in os.environ.get("LIBRARY_PATH", "").split(os.pathsep) if p]
    for d in reversed(lib_dirs):
        if Path(d).is_dir() and d not in existing_lib_path:
            existing_lib_path.insert(0, d)
    if existing_lib_path:
        os.environ["LIBRARY_PATH"] = os.pathsep.join(existing_lib_path)
    if flags:
        os.environ.setdefault("FLASHINFER_EXTRA_LDFLAGS", " ".join(flags))


def prepare_environment():
    # Set before SGLang/FlashInfer imports. Independently pinned environments
    # must not replace each other's JIT libraries in a shared default directory.
    import sys
    from pathlib import Path
    base = os.environ.setdefault("SGLANG_CACHE_DIR", str(Path(sys.prefix) / ".cache" / "sglang"))
    os.environ.setdefault("FLASHINFER_WORKSPACE_BASE", base)
    # Before worker creation / the first cuBLAS handle in that worker.
    value = os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if value != ":4096:8":
        raise RuntimeError("TwinQuant requires CUBLAS_WORKSPACE_CONFIG=:4096:8; rebuild the worker")
    _configure_jit_toolchain(base)


def configure_worker(contract="sglang_e2e_v2"):
    global _contract
    if contract not in ("sglang_e2e_v2", "g95_sdpa_v1"):
        raise ValueError("Unknown execution contract")
    _contract = contract
    prepare_environment()
    import torch
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    return snapshot()


def snapshot():
    import torch
    return {
        "contract": _contract,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
        "allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "allow_fp16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
        "allow_bf16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }
