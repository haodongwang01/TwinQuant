"""The independently pinned SGLang runtime contract."""
from importlib.metadata import PackageNotFoundError, distribution, version
import json
from functools import lru_cache

SGLANG_VERSION = "0.5.23"
SGLANG_COMMIT = "297e54fd105e974cdf401e5b4d20253a22c16f90"
MODEL_PACKAGE = "twinquant.integrations.sglang.models"
ARCHITECTURES = {
    "qwen3": "TwinQuantQwen3ForCausalLM",
    "llama": "TwinQuantLlamaForCausalLM",
}


@lru_cache(maxsize=1)
def runtime_dependencies():
    """Host-only dependency identity; never initialize a CUDA driver binding."""
    result = {}
    for name in ('sglang','torch','transformers','sglang-kernel','flashinfer-python',
                 'cuda-python','cuda-bindings','cuda-pathfinder'):
        try:result[name] = version(name)
        except PackageNotFoundError:result[name] = None
    return result


def check_runtime():
    expected = {"sglang": SGLANG_VERSION, "torch": "2.14.1", "transformers": "5.19.0"}
    for name, wanted in expected.items():
        try:
            actual = version(name).split("+")[0]
        except PackageNotFoundError as exc:
            raise RuntimeError("Install environments/sglang/requirements.lock in a separate environment") from exc
        if actual != wanted:
            raise RuntimeError(f"TwinQuant requires {name}=={wanted}; found {actual}")
    dist = distribution("sglang")
    from pathlib import Path
    from hashlib import sha256
    expected_files = json.loads(Path(__file__).with_name("api_contract.json").read_text())
    for relative, expected_hash in expected_files.items():
        file = Path(dist.locate_file("sglang/" + relative))
        if not file.is_file() or sha256(file.read_bytes()).hexdigest() != expected_hash:
            raise RuntimeError(f"SGLang source differs from pinned commit: {relative}")
    direct = dist.read_text("direct_url.json")
    if direct:
        vcs = json.loads(direct).get("vcs_info")
        if vcs and vcs.get("commit_id") != SGLANG_COMMIT:
            raise RuntimeError("SGLang source checkout does not match the pinned commit")


def check_device(device):
    from twinquant.kernels.build_cache import require_cuda_capability

    return require_cuda_capability(device)
