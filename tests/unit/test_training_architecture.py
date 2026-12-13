"""Architecture guards for twinquant.training layering, decoupling, and recipe defaults."""

from __future__ import annotations

import ast
from collections import defaultdict
from pathlib import Path

from twinquant.training.pipeline.config import TrainConfig
from twinquant.training.pipeline.manifest import digest, recipe_settings

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAINING_ROOT = REPO_ROOT / "twinquant" / "training"
DISCONNECTED_PACKAGES = ("inference", "generation", "evaluation", "integrations")


def _imported_twinquant_modules(path: Path, *, top_level_only: bool = False) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    nodes = tree.body if top_level_only else list(ast.walk(tree))
    found = set()
    for node in nodes:
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("twinquant."):
                    found.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("twinquant."):
            found.add(node.module)
    return found


def test_training_is_decoupled_from_inference_generation_evaluation_and_integrations():
    """Training must not import runtime/serving packages, and vice versa."""
    for path in sorted(TRAINING_ROOT.rglob("*.py")):
        for mod in _imported_twinquant_modules(path):
            pkg = mod.split(".")[1]
            assert pkg not in DISCONNECTED_PACKAGES, (
                f"{path.relative_to(REPO_ROOT)} illegally imports {mod}"
            )

    for pkg in DISCONNECTED_PACKAGES:
        pkg_root = REPO_ROOT / "twinquant" / pkg
        for path in sorted(pkg_root.rglob("*.py")):
            for mod in _imported_twinquant_modules(path):
                assert not mod.startswith("twinquant.training"), (
                    f"{path.relative_to(REPO_ROOT)} illegally imports {mod}"
                )


def test_training_root_is_clean_and_layered():
    """Root twinquant/training/ contains only __init__.py and cohesive subpackages."""
    root_py = sorted(p.name for p in TRAINING_ROOT.glob("*.py"))
    assert root_py == ["__init__.py"]

    subdirs = sorted(p.name for p in TRAINING_ROOT.iterdir() if p.is_dir() and p.name != "__pycache__")
    assert subdirs == [
        "artifacts",
        "kernels",
        "modeling",
        "moe",
        "pipeline",
        "quantization",
        "rotations",
        "stages",
    ]


def test_training_top_level_imports_form_strict_dag():
    """Top-level imports inside twinquant.training must have zero module cycles."""
    mod_files = {}
    for p in sorted(TRAINING_ROOT.rglob("*.py")):
        rel = p.relative_to(REPO_ROOT).with_suffix("")
        name = ".".join(rel.parts)
        if name.endswith(".__init__"):
            name = name[:-9]
        mod_files[name] = p

    graph: dict[str, set[str]] = defaultdict(set)
    for mod, path in mod_files.items():
        for target in _imported_twinquant_modules(path, top_level_only=True):
            if target in mod_files and target != mod:
                graph[mod].add(target)

    # Standard 3-color DFS cycle detection
    state: dict[str, int] = {}
    stack: list[str] = []

    def dfs(node: str):
        state[node] = 1
        stack.append(node)
        for nxt in sorted(graph.get(node, ())):
            if state.get(nxt, 0) == 1:
                cycle = stack[stack.index(nxt) :] + [nxt]
                raise AssertionError(f"Circular top-level import detected: {' -> '.join(cycle)}")
            if state.get(nxt, 0) == 0:
                dfs(nxt)
        stack.pop()
        state[node] = 2

    for mod in sorted(mod_files):
        if state.get(mod, 0) == 0:
            dfs(mod)


def test_gs64_defaults_to_gs64_full_and_preserves_fingerprints():
    """GS64 defaults to gs64_full; GS32 keeps baseline; fingerprints stay bit-identical."""
    gs32 = TrainConfig(model_path=Path("model_weights/Qwen3-8B"), group_size=32)
    assert gs32.dense_quality == "baseline"
    assert digest(recipe_settings(gs32)[1]) == "9f305cfcfc302a50ed8ea7e1c63fa8d9f89959f1fde3dbd734c6044f1f046815"

    gs64_auto = TrainConfig(
        model_path=Path("model_weights/Qwen3-8B"),
        group_size=64,
        qat_arithmetic="integer",
    )
    assert gs64_auto.dense_quality == "gs64_full"
    assert digest(recipe_settings(gs64_auto)[1]) == "c22856c85eb28333b753cf0008f4eed5d3f70e7c6673c21ad6cee6e558e900f8"

    gs64_baseline = TrainConfig(
        model_path=Path("model_weights/Qwen3-8B"),
        group_size=64,
        dense_quality="baseline",
    )
    assert gs64_baseline.dense_quality == "baseline"
    assert digest(recipe_settings(gs64_baseline)[1]) == "9f305cfcfc302a50ed8ea7e1c63fa8d9f89959f1fde3dbd734c6044f1f046815"
