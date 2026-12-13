"""Pure benchmark provenance and historical timing helpers."""

import hashlib
import json
from pathlib import Path
from twinquant.paths import PROJECT_ROOT

BASELINE_SECONDS = 38.294406885 * 3600


def read(path):
    return json.loads(Path(path).read_text())


def source_digest():
    paths = sorted([*PROJECT_ROOT.glob("twinquant/**/*.py"), *PROJECT_ROOT.glob("twinquant/kernels/csrc/*"),
                    *PROJECT_ROOT.glob("scripts/*.sh"), *PROJECT_ROOT.glob("tests/**/*.py"),
                    PROJECT_ROOT / "train.py", PROJECT_ROOT / "export.py", PROJECT_ROOT / "evaluate.py"])
    digest = hashlib.sha256()
    for path in paths:
        if path.is_file():
            digest.update(str(path.relative_to(PROJECT_ROOT)).encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()
