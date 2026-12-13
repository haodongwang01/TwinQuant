"""Content identities for model weights, tokenizers and evaluation code."""

import hashlib
from functools import lru_cache
from pathlib import Path

_verified_artifacts = {}


def artifact_files(root):
    root = Path(root).resolve()
    return sorted(
        p
        for p in root.iterdir()
        if p.is_file()
        and p.suffix in (".json", ".safetensors", ".bin", ".model", ".jinja")
    )


@lru_cache(maxsize=32)
def _hash_files(records):
    digest = hashlib.sha256()
    for filename, *_ in records:
        path = Path(filename)
        digest.update(path.name.encode())
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024**2), b""):
                digest.update(block)
    return digest.hexdigest()


def artifact_identity(root):
    records = artifact_records(root)
    if not records:
        raise ValueError("No model artifacts to identify")
    key = str(Path(root).resolve())
    cached = _verified_artifacts.get(key)
    if cached is not None and cached[0] == records:
        return cached[1]
    digest = _hash_files(tuple(tuple(row) for row in records))
    remember_artifact(root, digest, records)
    return digest


def artifact_records(root):
    """Record immutable file metadata alongside a previously computed digest."""
    records = []
    for path in artifact_files(root):
        stat = path.stat()
        # Small metadata can be replaced within one filesystem timestamp tick.
        small_hash = (
            hashlib.sha256(path.read_bytes()).hexdigest()
            if stat.st_size <= 1024**2
            else None
        )
        records.append(
            [str(path), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, small_hash]
        )
    return records


def remember_artifact(root, digest, records):
    """Reuse a pinned content hash only while every file's immutable stats match."""
    if artifact_records(root) != records:
        raise ValueError("Pinned model files changed")
    _verified_artifacts[str(Path(root).resolve())] = (records, digest)


def tokenizer_identity(root):
    digest = hashlib.sha256()
    for filename in (
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "tokenizer.model",
    ):
        path = Path(root) / filename
        if path.exists():
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()
