"""Read native model metadata without loading model frameworks."""
import json
from pathlib import Path
from types import SimpleNamespace

def model_config(path):
    path = Path(path)
    candidates = [path / "config.json"]
    for candidate in candidates:
        if candidate.is_file():
            return SimpleNamespace(**json.loads(candidate.read_text()))
    raise FileNotFoundError(f"No native model config found in {path}")
