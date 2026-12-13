"""Resolve installed CUTLASS headers without an experiment directory dependency."""
from importlib.util import find_spec
from pathlib import Path

def cutlass_include():
    spec=find_spec("flashinfer")
    if spec is None or spec.origin is None:
        raise RuntimeError("FlashInfer with bundled CUTLASS headers is required")
    path=Path(spec.origin).parent/"data/cutlass/include"
    if not (path/"cute/tensor.hpp").is_file():
        raise RuntimeError(f"CUTLASS headers missing: {path}")
    return str(path)
