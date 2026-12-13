"""Result of a completed training pipeline."""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional


@dataclass(frozen=True)
class RunResult:
    """Result returned by train."""

    return_code: int
    output_root: Path
    final_result: Optional[Dict[str, Any]]
