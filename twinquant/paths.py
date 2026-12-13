"""Shared filesystem defaults; no workflow imports."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = Path("/public/models/Llama-3.1-8B-Instruct")
DEFAULT_DATA_CACHE = PROJECT_ROOT / "datasets"
DEFAULT_BEST_MODEL = PROJECT_ROOT / "checkpoints/llama3.1-8b-int4"
