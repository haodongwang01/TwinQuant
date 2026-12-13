"""Configuration for exporting a completed run, without loading frameworks."""

from dataclasses import dataclass, replace
import json
from pathlib import Path


@dataclass(frozen=True)
class ExportConfig:
    run_root: Path
    gpus: str | None = None

    def __post_init__(self):
        object.__setattr__(self, "run_root", Path(self.run_root))
        if self.gpus is not None:
            ids = self.gpus.split(",")
            if len(ids) not in (1, 2) or len(set(ids)) != len(ids) or any(not x.isdecimal() for x in ids):
                raise ValueError("gpus must contain one or two distinct physical GPU IDs")

    @property
    def output_root(self):
        return self.run_root / "final"


def resolve_export(config):
    root = config.run_root.resolve()
    spec = json.loads((root / "pipeline.json").read_text())
    gpus = config.gpus if config.gpus is not None else ",".join(spec["settings"]["gpus"][:2])
    return replace(config, run_root=root, gpus=gpus)
