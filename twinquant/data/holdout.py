"""Disjoint validation and holdout blocks."""

from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Mapping, Sequence, Tuple


@dataclass(frozen=True)
class ValidationSplit:
    blocks: Tuple[Mapping[str, Any], ...]
    block_ids: Tuple[str, ...]


@dataclass(frozen=True)
class LongAlignHoldoutSplit:
    selection: ValidationSplit
    audit: ValidationSplit


def make_pure_wikitext_validation(
    blocks: Sequence[Mapping[str, Any]],
    block_ids: Sequence[str],
    *,
    split_name: str,
    required: int = 64,
) -> ValidationSplit:
    if str(split_name).lower() not in {"validation", "valid"}:
        raise ValueError(
            f"v12 checkpoint selection requires WikiText validation, got {split_name!r}"
        )
    if len(blocks) != len(block_ids):
        raise ValueError("WikiText validation block/id count mismatch")
    if len(blocks) != int(required):
        raise ValueError(
            f"v12 requires exactly {required} WikiText validation blocks, " f"got {len(blocks)}"
        )
    ids = tuple(str(value) for value in block_ids)
    if len(set(ids)) != len(ids):
        raise ValueError("WikiText validation block IDs must be unique")
    if any("train" in value.lower() or "test" in value.lower() for value in ids):
        raise ValueError("WikiText validation IDs contain train/test provenance")
    return ValidationSplit(tuple(blocks), ids)


def split_longalign_holdout(
    blocks: Sequence[Mapping[str, Any]],
    block_ids: Sequence[str],
) -> LongAlignHoldoutSplit:
    if len(blocks) != len(block_ids):
        raise ValueError("LongAlign holdout block/id count mismatch")
    if len(blocks) < 16:
        raise ValueError("v12 requires at least 16 LongAlign holdout blocks")
    ids = tuple(str(value) for value in block_ids[:16])
    if len(set(ids)) != 16:
        raise ValueError("LongAlign holdout IDs must be unique")
    selection = ValidationSplit(tuple(blocks[:8]), ids[:8])
    audit = ValidationSplit(tuple(blocks[8:16]), ids[8:16])
    if set(selection.block_ids) & set(audit.block_ids):
        raise ValueError("LongAlign selection and audit IDs overlap")
    return LongAlignHoldoutSplit(selection=selection, audit=audit)
