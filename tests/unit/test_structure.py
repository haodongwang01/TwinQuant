"""Keep public entry points small and dependencies on supported packages only."""

import ast
from importlib.util import resolve_name
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
PACKAGES = {"adapters", "training", "data", "evaluation", "artifacts", "inference", "kernels", "exporting", "integrations"}


def test_entry_points_and_package_boundaries():
    assert {p.name for p in ROOT.glob("*.py")} == {"train.py", "export.py", "evaluate.py"}
    package = ROOT / "twinquant"
    assert {p.name for p in package.glob("*.py")} == {"__init__.py", "paths.py", "processes.py"}
    assert {p.name for p in package.iterdir() if p.is_dir() and p.name != "__pycache__"} == PACKAGES


def test_internal_imports_resolve_without_legacy_modules_or_tests():
    paths = list((ROOT / "twinquant").rglob("*.py"))
    modules = {
        ".".join(p.relative_to(ROOT).with_suffix("").parts).removesuffix(".__init__") for p in paths
    }
    for path in paths:
        own = ".".join(path.relative_to(ROOT).with_suffix("").parts).removesuffix(".__init__")
        package = own if path.name == "__init__.py" else own.rpartition(".")[0]
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom):
                target = (
                    resolve_name("." * node.level + (node.module or ""), package)
                    if node.level
                    else node.module or ""
                )
                assert not target.startswith("tests"), path
                if target.startswith("twinquant"):
                    assert target in modules, (path, target)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("tests"), path
                    if alias.name.startswith("twinquant"):
                        assert alias.name in modules, (path, alias.name)


def test_test_modules_share_helpers_instead_of_importing_tests():
    for path in (ROOT / "tests").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom):
                name = node.module or ""
                assert not name.startswith(
                    ("test_", "tests.unit.test_", "tests.integration.test_")
                ), path


def test_public_python_training_uses_current_recipe_and_rejects_retired_strategy():
    import pytest
    from twinquant import TrainConfig

    assert TrainConfig().strategy == "ce_kd"
    with pytest.raises(ValueError, match="ce_kd"):
        TrainConfig(strategy="decision_margin")


def test_workflow_dependencies_are_one_way():
    forbidden = {
        "training": {"inference", "evaluation", "exporting", "integrations"},
        "inference": {"training", "evaluation", "exporting", "integrations"},
        "evaluation": {"training", "exporting"},
        "exporting": {"evaluation", "integrations"},
        "integrations": {"training", "exporting"},
        "kernels": {"training", "inference", "evaluation", "exporting", "integrations"},
        "adapters": {"training", "inference", "evaluation", "exporting", "integrations"},
        "data": {"training", "inference", "evaluation", "exporting", "integrations"},
        "artifacts": {"training", "inference", "evaluation", "exporting", "integrations"},
    }
    for owner, excluded in forbidden.items():
        for path in (ROOT / "twinquant" / owner).rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text())):
                targets = ([node.module or ""] if isinstance(node, ast.ImportFrom) else
                           [a.name for a in node.names] if isinstance(node, ast.Import) else [])
                for target in targets:
                    assert not any(target == "twinquant." + name or target.startswith("twinquant." + name + ".")
                                   for name in excluded), (path, target)


def test_fresh_imports_do_not_cross_workflow_boundaries():
    import subprocess
    import sys

    for modules, excluded in (
        (("twinquant.inference.artifacts", "twinquant.evaluation.session"), ("training", "exporting")),
        (("twinquant.training.pipeline.orchestrator",), ("inference", "evaluation", "exporting")),
    ):
        code = (
            "import importlib, sys; "
            f"[importlib.import_module(m) for m in {modules!r}]; "
            f"bad = [m for m in sys.modules if any(m == 'twinquant.' + p or m.startswith('twinquant.' + p + '.') for p in {excluded!r})]; "
            "assert not bad, bad"
        )
        subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True, capture_output=True, text=True)
