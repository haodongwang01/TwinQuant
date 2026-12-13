"""Optional isolated build directories; native defaults remain unchanged."""
from hashlib import sha256
import os
from pathlib import Path
import sys


from functools import lru_cache
import shutil
import subprocess

MIN_CUDA_CAPABILITY = (8, 0)


def parse_capability(value):
    """Normalize an SM capability specifier into a ``(major, minor)`` tuple."""
    if isinstance(value, tuple) and len(value) == 2:
        return int(value[0]), int(value[1])
    text = str(value).strip().lower().removeprefix("sm_").removeprefix("sm")
    if "." in text:
        major, minor = text.split(".", 1)
        return int(major), int(minor)
    if len(text) >= 2 and text.isdigit():
        return int(text[:-1]), int(text[-1])
    raise ValueError(f"Unsupported CUDA capability specifier: {value!r}")


def _cuda_index(device=None):
    import torch

    if device is None:
        return torch.cuda.current_device()
    resolved = torch.device(device)
    if resolved.type != "cuda":
        raise RuntimeError(f"Expected a CUDA device, got {resolved}")
    return torch.cuda.current_device() if resolved.index is None else resolved.index


def device_capability(device=None):
    """Return ``(major, minor)`` for the target CUDA device, or None on CPU."""
    override = os.environ.get("TWINQUANT_CUDA_ARCH")
    import torch

    if torch.cuda.is_available():
        if device is not None and torch.device(device).type != "cuda":
            return None
        return tuple(torch.cuda.get_device_capability(_cuda_index(device)))
    if override:
        return parse_capability(override)
    return None


def require_cuda_capability(device=None, *, min_capability=MIN_CUDA_CAPABILITY,
                            exact_capability=None, message=None):
    """Validate CUDA availability and capability against adaptive or exact bounds."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(message or "TwinQuant CUDA operators require a CUDA device")
    cap = tuple(torch.cuda.get_device_capability(_cuda_index(device)))
    if exact_capability is not None and cap != exact_capability:
        exp = f"SM{exact_capability[0]}{exact_capability[1]}"
        raise RuntimeError(message or f"This operator requires {exp}; got SM{cap[0]}{cap[1]}")
    if cap < min_capability:
        req = f"SM{min_capability[0]}{min_capability[1]}+"
        raise RuntimeError(message or f"TwinQuant requires CUDA {req}; got SM{cap[0]}{cap[1]}")
    return cap


def capability_tag(capability=None, *, device=None):
    """Return a normalized cache tag like ``sm89`` or ``host``."""
    cap = parse_capability(capability) if capability is not None else device_capability(device)
    if cap is None:
        return "host"
    return f"sm{cap[0]}{cap[1]}"


def cuda_arch_cflags(capability=None, *, device=None, accelerated=False, extra=()):
    """Build nvcc architecture flags dynamically from the detected SM capability."""
    cap = (parse_capability(capability) if capability is not None
           else require_cuda_capability(device))
    major, minor = cap
    suffix = "a" if accelerated and cap >= (9, 0) else ""
    arch = f"{major}{minor}{suffix}"
    return [
        "-O3",
        "-lineinfo",
        "--threads=4",
        "-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",
        f"-gencode=arch=compute_{arch},code=sm_{arch}",
        *extra,
    ]


@lru_cache(maxsize=8)
def _nvcc_major(nvcc_path):
    try:
        out = subprocess.check_output([nvcc_path, "--version"], text=True, stderr=subprocess.STDOUT)
    except Exception:
        return None
    for token in out.split():
        if token.startswith("V") and "." in token[1:]:
            return token[1:].split(".", 1)[0]
    return None


@lru_cache(maxsize=1)
def resolve_cuda_home():
    """Find a CUDA toolkit whose nvcc matches PyTorch's CUDA major version."""
    import torch

    cuda_ver = torch.version.cuda or ""
    target_major = cuda_ver.split(".", 1)[0] if cuda_ver else ""
    candidates = []
    explicit = os.environ.get("TWINQUANT_CUDA_HOME")
    if explicit:
        candidates.append(Path(explicit))

    nvidia_root = Path(torch.__file__).resolve().parents[1] / "nvidia"
    if nvidia_root.is_dir():
        for name in (f"cu{target_major}", "cuda_nvcc", "cuda_runtime"):
            if (nvidia_root / name).is_dir():
                candidates.append(nvidia_root / name)
        for child in sorted(nvidia_root.iterdir()):
            if (child / "bin" / "nvcc").is_file():
                candidates.append(child)

    env_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    if env_home:
        candidates.append(Path(env_home))
    if cuda_ver:
        candidates.append(Path(f"/usr/local/cuda-{cuda_ver}"))
    if target_major:
        candidates.append(Path(f"/usr/local/cuda-{target_major}"))
    candidates.append(Path(sys.prefix))
    candidates.append(Path("/usr/local/cuda"))
    nvcc_bin = shutil.which("nvcc")
    if nvcc_bin:
        candidates.append(Path(nvcc_bin).resolve().parents[1])

    fallback = None
    seen = set()
    for root in candidates:
        nvcc = root / "bin" / "nvcc"
        key = str(root)
        if key in seen or not nvcc.is_file():
            continue
        seen.add(key)
        if fallback is None:
            fallback = root
        major = _nvcc_major(str(nvcc))
        if not target_major or major == target_major:
            os.environ["CUDA_HOME"] = str(root)
            os.environ["CUDA_PATH"] = str(root)
            bin_dir = str(root / "bin")
            if bin_dir not in os.environ.get("PATH", "").split(os.pathsep):
                os.environ["PATH"] = f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}"
            return root
    return fallback


def build_directory(name, *, capability=None, with_cuda=True):
    """Return an architecture- and toolchain-isolated extension build directory."""
    tag = capability_tag(capability) if with_cuda else "host"
    default = Path(__file__).resolve().parents[2] / ".cache" / tag / name
    root = os.environ.get("TWINQUANT_EXTENSION_CACHE")
    if not root:
        return default
    import torch
    identity = "|".join((sys.executable, sys.implementation.cache_tag,
                         torch.__version__, str(torch.version.cuda),
                         str(torch._C._GLIBCXX_USE_CXX11_ABI), tag))
    return Path(root) / sha256(identity.encode()).hexdigest()[:16] / name


def _cuda_link_flags(cuda_home, build_dir):
    if cuda_home is None:
        return []
    cuda_root = Path(cuda_home)
    for subdir in ("lib64", "lib"):
        lib_dir = cuda_root / subdir
        if not lib_dir.is_dir():
            continue
        if (lib_dir / "libcudart.so").exists():
            return [f"-L{lib_dir}"]
        versioned = sorted(lib_dir.glob("libcudart.so.*"))
        if versioned:
            shim = Path(build_dir) / "libcudart.so"
            target = versioned[0].resolve()
            if shim.is_symlink() or shim.exists():
                if shim.resolve() != target:
                    shim.unlink()
                    shim.symlink_to(target)
            else:
                shim.symlink_to(target)
            return [f"-L{build_dir}", f"-L{lib_dir}", f"-Wl,-rpath,{lib_dir}"]
    return []


def load_cuda_extension(name, sources, build_name, *, capability=None, device=None,
                        accelerated=False, extra_cflags=("-O3",), extra_cuda_cflags=(),
                        extra_include_paths=(), extra_ldflags=(), with_cuda=True,
                        is_python_module=False, verbose=False):
    """Compile or load a CUDA/C++ extension cleanly against detected device arch."""
    from torch.utils.cpp_extension import load

    for bin_dir in (str(Path(sys.prefix) / "bin"), str(Path(sys.executable).parent)):
        if bin_dir not in os.environ.get("PATH", "").split(os.pathsep):
            os.environ["PATH"] = f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}"
    cap = None
    cuda_home = None
    if with_cuda:
        cap = (parse_capability(capability) if capability is not None
               else require_cuda_capability(device))
        cuda_home = resolve_cuda_home()
    build = build_directory(build_name, capability=cap, with_cuda=with_cuda)
    build.mkdir(parents=True, exist_ok=True)
    cuda_flags = (cuda_arch_cflags(cap, accelerated=accelerated, extra=extra_cuda_cflags)
                  if with_cuda else [])
    ldflags = [*([] if not with_cuda else _cuda_link_flags(cuda_home, build)), *extra_ldflags]
    includes = [str(p) for p in extra_include_paths] or None
    return load(
        name=name,
        sources=[str(s) for s in sources],
        build_directory=str(build),
        extra_cflags=list(extra_cflags),
        extra_cuda_cflags=cuda_flags,
        extra_include_paths=includes,
        extra_ldflags=ldflags,
        with_cuda=with_cuda,
        is_python_module=is_python_module,
        verbose=verbose,
    )
