# coding=utf-8
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# This code is based on QuaRot(https://github.com/spcl/QuaRot/tree/main/quarot).
# Licensed under Apache License 2.0.

"""Deterministic tokenization and fixed-length WikiText blocks."""
from typing import Any, Dict, Optional
import torch


class CustomJsonDataset(torch.utils.data.Dataset):
    """Token-block map dataset with deterministic, no-replacement sampling.

    The previous implementation inherited ``IterableDataset`` despite defining
    ``__getitem__``. Transformers therefore skipped ``RandomSampler`` and every
    epoch consumed the same order. This class is intentionally map-style.

    Random sampling is performed over complete, non-overlapping source blocks.
    That gives reproducible block identities and prevents duplicate/overlapping
    samples inside a split while still allowing Trainer to reshuffle indices.
    """

    def __init__(
        self,
        dataset,
        tokenizer,
        block_size: int = 1024,
        max_samples: Optional[int] = None,
        *,
        num_blocks: Optional[int] = None,
        random_seed: int = 0,
        shuffle_blocks: bool = False,
        strict_num_blocks: bool = False,
        dataset_id: str = "dataset",
        excluded_block_indices: Optional[set[int]] = None,
    ) -> None:
        self.tokenizer = tokenizer
        self.block_size = int(block_size)
        if self.block_size <= 0:
            raise ValueError(f"block_size must be positive, got {self.block_size}")
        self.max_samples = int(max_samples) if max_samples is not None else -1
        self.requested_num_blocks = int(num_blocks) if num_blocks is not None else -1
        self.random_seed = int(random_seed)
        self.shuffle_blocks = bool(shuffle_blocks)
        self.strict_num_blocks = bool(strict_num_blocks)
        self.dataset_id = str(dataset_id)
        self.excluded_block_indices = frozenset(
            int(index) for index in (excluded_block_indices or set())
        )
        self.raw_sample_count = 0

        token_stream = []
        for row in dataset:
            if self.max_samples > 0 and self.raw_sample_count >= self.max_samples:
                break
            encoded = self.tokenize_function(row)
            ids = encoded["input_ids"]
            if torch.is_tensor(ids):
                ids = ids.detach().cpu().reshape(-1).tolist()
            elif ids and isinstance(ids[0], (list, tuple)):
                ids = [token for item in ids for token in item]
            token_stream.extend(int(token) for token in ids)
            self.raw_sample_count += 1

        self.total_token_count = len(token_stream)
        self.available_num_blocks = self.total_token_count // self.block_size
        eligible_indices = [
            index
            for index in range(self.available_num_blocks)
            if index not in self.excluded_block_indices
        ]
        self.eligible_num_blocks = len(eligible_indices)
        if (
            self.requested_num_blocks > 0
            and self.strict_num_blocks
            and self.eligible_num_blocks < self.requested_num_blocks
        ):
            raise ValueError(
                f"Requested {self.requested_num_blocks} complete blocks from {self.dataset_id}, "
                f"but only {self.eligible_num_blocks} are eligible "
                f"({self.total_token_count} tokens, block_size={self.block_size})"
            )

        take = self.eligible_num_blocks
        if self.requested_num_blocks > 0:
            take = min(take, self.requested_num_blocks)
        if self.shuffle_blocks and self.eligible_num_blocks > 0:
            generator = torch.Generator(device="cpu")
            generator.manual_seed(self.random_seed)
            order = torch.randperm(self.eligible_num_blocks, generator=generator)[:take].tolist()
            source_indices = [eligible_indices[index] for index in order]
        else:
            source_indices = eligible_indices[:take]

        self.source_block_indices = tuple(int(index) for index in source_indices)
        self.block_ids = tuple(f"{self.dataset_id}:{index}" for index in self.source_block_indices)
        self.input_ids = [
            token_stream[index * self.block_size : (index + 1) * self.block_size]
            for index in self.source_block_indices
        ]
        self.labels = [list(ids) for ids in self.input_ids]
        self.data = [
            {"input_ids": self.input_ids[i], "labels": self.labels[i]}
            for i in range(len(self.input_ids))
        ]

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, i) -> Dict[str, Any]:
        return {"input_ids": list(self.input_ids[i]), "labels": list(self.labels[i])}

    def tokenize_function(self, examples):
        return self.tokenizer(examples["text"])
