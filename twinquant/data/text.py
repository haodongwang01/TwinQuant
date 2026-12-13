"""Load local text datasets without importing training controllers."""

from typing import Any, Dict, List, Optional, Tuple
import datasets
from pathlib import Path


def _resolve_dataset_files(dataset_path: str) -> Tuple[str, Dict[str, Any]]:
    path = Path(dataset_path)
    if path.is_file():
        suffix = path.suffix.lower()
        if suffix in (".json", ".jsonl"):
            return "json", {"train": str(path)}
        if suffix == ".parquet":
            return "parquet", {"train": str(path)}
        raise ValueError(f"Unsupported dataset file type: {path}")

    def pick(*patterns: str) -> Optional[List[str]]:
        for pattern in patterns:
            files = sorted(str(p) for p in path.glob(pattern))
            if files:
                return files
        return None

    train_files = pick("train-*.parquet", "train*.parquet", "train*.jsonl", "train*.json")
    valid_files = pick(
        "validation-*.parquet", "valid-*.parquet", "validation*.parquet", "valid*.parquet"
    )
    test_files = pick("test-*.parquet", "test*.parquet")
    if train_files is None:
        raise FileNotFoundError(f"Cannot find train files under {path}")
    fmt = "json" if any(f.endswith((".json", ".jsonl")) for f in train_files) else "parquet"
    data_files: Dict[str, Any] = {"train": train_files}
    if valid_files is not None:
        data_files["validation"] = valid_files
    if test_files is not None:
        data_files["test"] = test_files
    return fmt, data_files


def _load_text_dataset(dataset_path: str):
    fmt, data_files = _resolve_dataset_files(dataset_path)
    return datasets.load_dataset(fmt, data_files=data_files)
