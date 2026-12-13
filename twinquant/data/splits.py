"""Stable block identities and disjoint training/validation splits."""

from __future__ import annotations
from twinquant.data.recipe import DataRecipe
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple


class DataSplitError(RuntimeError):
    """Raised when training and validation data invariants are violated."""


@dataclass(frozen=True)
class BlockSplit:
    blocks: Tuple[Mapping[str, Any], ...]
    block_ids: Tuple[str, ...]
    sources: Tuple[str, ...]

    def __post_init__(self) -> None:
        if not (len(self.blocks) == len(self.block_ids) == len(self.sources)):
            raise ValueError("BlockSplit blocks/ids/sources length mismatch")
        if len(set(self.block_ids)) != len(self.block_ids):
            raise ValueError("BlockSplit IDs must be unique")


@dataclass(frozen=True)
class DataSplits:
    train: BlockSplit
    ppl_selection: BlockSplit
    choice_selection: BlockSplit
    choice_audit: BlockSplit

    def audit(self) -> Dict[str, Any]:
        values = {
            "train": set(self.train.block_ids),
            "ppl_selection": set(self.ppl_selection.block_ids),
            "choice_selection": set(self.choice_selection.block_ids),
            "choice_audit": set(self.choice_audit.block_ids),
        }
        overlaps: Dict[str, list[str]] = {}
        labels = tuple(values)
        for left_index, left in enumerate(labels):
            for right in labels[left_index + 1 :]:
                common = sorted(values[left] & values[right])
                if common:
                    overlaps[f"{left}__{right}"] = common
        if overlaps:
            raise DataSplitError(f"Data block splits overlap: {overlaps}")
        return {
            "counts": {name: len(ids) for name, ids in values.items()},
            "block_ids": {
                "train": list(self.train.block_ids),
                "ppl_selection": list(self.ppl_selection.block_ids),
                "choice_selection": list(self.choice_selection.block_ids),
                "choice_audit": list(self.choice_audit.block_ids),
            },
            "overlaps": overlaps,
        }


def _copy_blocks(values: Sequence[Mapping[str, Any]]) -> Tuple[Mapping[str, Any], ...]:
    return tuple(
        {
            "input_ids": list(value["input_ids"]),
            "labels": list(value.get("labels", value["input_ids"])),
        }
        for value in values
    )


def build_splits(
    data: Any,
    config: Optional[DataRecipe] = None,
) -> DataSplits:
    cfg = (config or DataRecipe()).validate()
    provider = data.train
    wiki_train = tuple(provider.wiki_blocks)
    long_train = tuple(provider.longalign_blocks)
    wiki_train_ids = tuple(str(value) for value in provider.wiki_ids)
    long_train_ids = tuple(str(value) for value in provider.longalign_ids)
    if len(wiki_train) != cfg.wiki_train_blocks:
        raise DataSplitError("WikiText training block count mismatch")
    if len(long_train) != cfg.longalign_train_blocks:
        raise DataSplitError("LongAlign training block count mismatch")
    wiki_validation = tuple(data.wiki_validation)
    wiki_validation_ids = tuple(str(value) for value in data.wiki_validation_ids)
    if len(wiki_validation) != cfg.wiki_validation_blocks:
        raise DataSplitError("WikiText validation block count mismatch")
    long_selection = tuple(data.longalign_selection)
    long_selection_ids = tuple(str(value) for value in data.longalign_selection_ids)
    long_audit = tuple(data.longalign_audit)
    long_audit_ids = tuple(str(value) for value in data.longalign_audit_ids)
    if len(long_selection) != cfg.choice_selection_longalign_blocks:
        raise DataSplitError("LongAlign selection block count mismatch")
    if len(long_audit) != cfg.choice_audit_longalign_blocks:
        raise DataSplitError("LongAlign audit block count mismatch")

    ppl_end = cfg.ppl_selection_wiki_blocks
    choice_end = ppl_end + cfg.choice_selection_wiki_blocks
    audit_end = choice_end + cfg.choice_audit_wiki_blocks
    splits = DataSplits(
        train=BlockSplit(
            blocks=_copy_blocks((*wiki_train, *long_train)),
            block_ids=(*wiki_train_ids, *long_train_ids),
            sources=(
                *("wikitext" for _ in wiki_train),
                *("longalign" for _ in long_train),
            ),
        ),
        ppl_selection=BlockSplit(
            blocks=_copy_blocks(wiki_validation[:ppl_end]),
            block_ids=wiki_validation_ids[:ppl_end],
            sources=tuple("wikitext" for _ in range(ppl_end)),
        ),
        choice_selection=BlockSplit(
            blocks=_copy_blocks((*wiki_validation[ppl_end:choice_end], *long_selection)),
            block_ids=(
                *wiki_validation_ids[ppl_end:choice_end],
                *long_selection_ids,
            ),
            sources=(
                *("wikitext" for _ in range(cfg.choice_selection_wiki_blocks)),
                *("longalign" for _ in long_selection),
            ),
        ),
        choice_audit=BlockSplit(
            blocks=_copy_blocks((*wiki_validation[choice_end:audit_end], *long_audit)),
            block_ids=(
                *wiki_validation_ids[choice_end:audit_end],
                *long_audit_ids,
            ),
            sources=(
                *("wikitext" for _ in range(cfg.choice_audit_wiki_blocks)),
                *("longalign" for _ in long_audit),
            ),
        ),
    )
    splits.audit()
    return splits
