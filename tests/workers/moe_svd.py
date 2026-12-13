"""Cold-process dual-GPU SVD equality and RNG isolation regression."""

import os
from types import SimpleNamespace

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch

from twinquant.training.moe.calibrate import _decompose, decompose_layer


def main():
    if torch.cuda.device_count() != 2:
        raise ValueError("This regression requires exactly two visible CUDA devices")
    torch.set_num_threads(2)
    torch.manual_seed(31)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    shapes = [(512, 256), (256, 512), (256, 256), (128, 256)] * 2
    modules = {
        str(i): SimpleNamespace(weight=torch.randn(*shape))
        for i, shape in enumerate(shapes)
    }
    cpu_rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state_all()
    # No earlier CUDA linear algebra call may mask its lazy initialization.
    actual = decompose_layer(modules, 64, 17, 2, "cuda:0")
    assert torch.equal(torch.get_rng_state(), cpu_rng)
    assert all(torch.equal(a, b) for a, b in zip(cuda_rng, torch.cuda.get_rng_state_all()))
    for i, (name, module) in enumerate(modules.items()):
        expected = _decompose(module.weight, 64, 17 + 2 * len(modules) + i, f"cuda:{i % 2}")
        for a, b in zip(actual[name], expected):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
    print("Cold dual-GPU SVD passed: serial equality and global RNG isolation.", flush=True)


if __name__ == "__main__":
    main()
