"""Build the fixed WikiText and LongAlign block inventory."""

from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from twinquant.data.holdout import make_pure_wikitext_validation, split_longalign_holdout
from twinquant.data.tokenization import CustomJsonDataset


@dataclass
class MixedBlockProvider:
    wiki_blocks: Sequence[Mapping[str, Any]]
    longalign_blocks: Sequence[Mapping[str, Any]]
    wiki_ids: Sequence[str]
    longalign_ids: Sequence[str]
    wiki_per_long: int
    seed: int

    def __post_init__(self) -> None:
        from twinquant.data.longalign import FixedRatioSchedule

        if len(self.wiki_blocks) != len(self.wiki_ids):
            raise ValueError("WikiText block/id count mismatch")
        if len(self.longalign_blocks) != len(self.longalign_ids):
            raise ValueError("LongAlign block/id count mismatch")
        self.schedule = FixedRatioSchedule(
            len(self.wiki_blocks),
            len(self.longalign_blocks),
            wiki_per_long=int(self.wiki_per_long),
            seed=int(self.seed),
        )

    def block_at(self, index: int) -> Tuple[Dict[str, Any], str]:
        source, source_index = self.schedule.source_at(int(index))
        if source == "wiki":
            value = self.wiki_blocks[source_index]
            block_id = self.wiki_ids[source_index]
        else:
            value = self.longalign_blocks[source_index]
            block_id = self.longalign_ids[source_index]
        return {
            "input_ids": list(value["input_ids"]),
            "labels": list(value.get("labels", value["input_ids"])),
        }, str(block_id)


@dataclass
class DataBundle:
    train: MixedBlockProvider
    wiki_validation: List[Dict[str, Any]]
    wiki_validation_ids: Tuple[str, ...]
    longalign_selection: List[Dict[str, Any]]
    longalign_selection_ids: Tuple[str, ...]
    longalign_audit: List[Dict[str, Any]]
    longalign_audit_ids: Tuple[str, ...]
    audit: Dict[str, Any]

    @property
    def ce_blocks(self) -> List[Dict[str, Any]]:
        return self.wiki_validation


def build_blocks(
    *,
    tokenizer: Any,
    wiki_dataset_path: str,
    longalign_path: str,
    wiki_per_long: int,
    block_size: int,
    seed: int,
    wiki_validation_blocks: int = 64,
    wiki_validation_block_size: Optional[int] = None,
    wiki_train_blocks: int = 1024,
    longalign_train_blocks: int = 256,
    longalign_holdout_blocks: int = 16,
) -> DataBundle:
    from twinquant.data.text import _load_text_dataset
    from twinquant.data.longalign import load_longalign_blocks

    datasets = _load_text_dataset(wiki_dataset_path)
    if "train" not in datasets:
        raise KeyError("WikiText train split is required")
    validation_name = "validation" if "validation" in datasets else "valid"
    if validation_name not in datasets:
        raise KeyError("WikiText validation split is required")

    wiki_train = CustomJsonDataset(
        datasets["train"],
        tokenizer,
        block_size=int(block_size),
        max_samples=-1,
        num_blocks=int(wiki_train_blocks),
        random_seed=int(seed),
        shuffle_blocks=True,
        strict_num_blocks=True,
        dataset_id="wikitext:train",
    )
    validation_block_size = (
        int(block_size) if wiki_validation_block_size is None else int(wiki_validation_block_size)
    )
    if validation_block_size <= 0 or validation_block_size > int(block_size):
        raise ValueError(
            "wiki_validation_block_size must be positive and no larger than "
            f"block_size={block_size}, got {validation_block_size}"
        )
    wiki_validation = CustomJsonDataset(
        datasets[validation_name],
        tokenizer,
        block_size=validation_block_size,
        max_samples=-1,
        num_blocks=int(wiki_validation_blocks),
        random_seed=int(seed) + 1,
        shuffle_blocks=True,
        strict_num_blocks=True,
        dataset_id=f"wikitext:{validation_name}",
    )
    validation_blocks = [wiki_validation[index] for index in range(len(wiki_validation))]
    validation = make_pure_wikitext_validation(
        validation_blocks,
        wiki_validation.block_ids,
        split_name=validation_name,
        required=int(wiki_validation_blocks),
    )

    long_audit: Dict[str, Any] = {}
    long_train, long_holdout = load_longalign_blocks(
        longalign_path,
        tokenizer,
        train_count=int(longalign_train_blocks),
        holdout_count=int(longalign_holdout_blocks),
        block_size=int(block_size),
        seed=int(seed),
        audit=long_audit,
    )
    long_ids = [str(value["block_id"]) for value in long_holdout]
    long_split = split_longalign_holdout(long_holdout, long_ids)
    train_blocks = [wiki_train[index] for index in range(len(wiki_train))]
    train_ids = tuple(str(value) for value in wiki_train.block_ids)
    long_train_ids = tuple(str(value["block_id"]) for value in long_train)
    if set(long_train_ids) & set(long_ids):
        raise RuntimeError("LongAlign train and holdout IDs overlap")

    return DataBundle(
        train=MixedBlockProvider(
            wiki_blocks=train_blocks,
            longalign_blocks=long_train,
            wiki_ids=train_ids,
            longalign_ids=long_train_ids,
            wiki_per_long=int(wiki_per_long),
            seed=int(seed),
        ),
        wiki_validation=[
            {
                "input_ids": list(value["input_ids"]),
                "labels": list(value.get("labels", value["input_ids"])),
            }
            for value in validation.blocks
        ],
        wiki_validation_ids=validation.block_ids,
        longalign_selection=[
            {
                "input_ids": list(value["input_ids"]),
                "labels": list(value.get("labels", value["input_ids"])),
            }
            for value in long_split.selection.blocks
        ],
        longalign_selection_ids=long_split.selection.block_ids,
        longalign_audit=[
            {
                "input_ids": list(value["input_ids"]),
                "labels": list(value.get("labels", value["input_ids"])),
            }
            for value in long_split.audit.blocks
        ],
        longalign_audit_ids=long_split.audit.block_ids,
        audit={
            "wiki_train_ids": list(train_ids),
            "wiki_validation_ids": list(validation.block_ids),
            "longalign_train_ids": list(long_train_ids),
            "longalign_selection_ids": list(long_split.selection.block_ids),
            "longalign_audit_ids": list(long_split.audit.block_ids),
            "longalign_dedup": long_audit,
            "wiki_per_long": int(wiki_per_long),
            "block_size": int(block_size),
            "wiki_validation_block_size": validation_block_size,
            "requested_counts": {
                "wiki_train": int(wiki_train_blocks),
                "wiki_validation": int(wiki_validation_blocks),
                "longalign_train": int(longalign_train_blocks),
                "longalign_holdout": int(longalign_holdout_blocks),
            },
        },
    )
