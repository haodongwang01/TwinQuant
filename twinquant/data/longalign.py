"""LongAlign record selection, rendering and deterministic mixed sampling."""

from __future__ import annotations
import hashlib
import heapq
import json
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple
import torch


def _stable_hash(seed: int, value: str) -> int:
    digest = hashlib.blake2b(f"{int(seed)}:{value}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, byteorder="big", signed=False)


def deduplicate_longalign_records(
    records: Iterable[Mapping[str, Any]],
) -> Tuple[List[Mapping[str, Any]], Dict[str, int]]:
    """Choose one reorder-stable canonical representative per stable ID."""

    winners: Dict[str, Tuple[bytes, Mapping[str, Any]]] = {}
    total_rows = 0
    duplicate_rows = 0
    conflicting_rows = 0
    for record in records:
        total_rows += 1
        raw_id = record.get("id")
        record_id = "" if raw_id is None else str(raw_id).strip()
        if not record_id:
            raise ValueError("Every LongAlign record must have a stable non-empty id")
        canonical = json.dumps(
            dict(record),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        fingerprint = hashlib.blake2b(canonical, digest_size=16).digest()
        previous = winners.get(record_id)
        if previous is None:
            winners[record_id] = (fingerprint, record)
            continue
        duplicate_rows += 1
        if fingerprint != previous[0]:
            conflicting_rows += 1
        if fingerprint < previous[0]:
            winners[record_id] = (fingerprint, record)

    unique = [winners[record_id][1] for record_id in sorted(winners)]
    return unique, {
        "total_rows": total_rows,
        "unique_ids": len(unique),
        "duplicate_rows": duplicate_rows,
        "conflicting_rows": conflicting_rows,
    }


def select_longalign_records(
    records: Iterable[Mapping[str, Any]],
    *,
    train_count: int,
    holdout_count: int,
    seed: int,
) -> Tuple[List[Mapping[str, Any]], List[Mapping[str, Any]]]:
    total = int(train_count) + int(holdout_count)
    if total <= 0:
        return [], []
    heap: List[Tuple[int, int, Mapping[str, Any]]] = []
    seen = 0
    seen_ids: set[str] = set()
    for index, record in enumerate(records):
        raw_id = record.get("id")
        record_id = "" if raw_id is None else str(raw_id).strip()
        if not record_id:
            raise ValueError("Every LongAlign record must have a stable non-empty id")
        if record_id in seen_ids:
            raise ValueError(f"Duplicate LongAlign stable id: {record_id}")
        seen_ids.add(record_id)
        score = _stable_hash(seed, record_id)
        item = (-score, index, record)
        if len(heap) < total:
            heapq.heappush(heap, item)
        elif score < -heap[0][0]:
            heapq.heapreplace(heap, item)
        seen += 1
    if len(heap) < total:
        raise ValueError(f"Requested {total} LongAlign records, found only {seen}")
    selected = sorted(
        [(-negative, index, record) for negative, index, record in heap],
        key=lambda item: (item[0], item[1]),
    )
    holdout = [item[2] for item in selected[: int(holdout_count)]]
    train = [item[2] for item in selected[int(holdout_count) :]]
    return train, holdout


def render_longalign_record(record: Mapping[str, Any], tokenizer) -> str:
    messages = list(record.get("messages", []) or [])
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
            )
        except Exception:
            pass
    return "\n\n".join(
        f"{str(item.get('role', 'user'))}: {str(item.get('content', ''))}" for item in messages
    )


def token_block(
    text: str,
    tokenizer,
    *,
    block_size: int,
    seed: int,
    record_id: str,
) -> Dict[str, List[int]]:
    encoded = tokenizer(text, add_special_tokens=False)
    ids = encoded["input_ids"]
    if torch.is_tensor(ids):
        ids = ids.detach().cpu().reshape(-1).tolist()
    if ids and isinstance(ids[0], (list, tuple)):
        ids = [token for row in ids for token in row]
    ids = [int(token) for token in ids]
    if len(ids) < block_size:
        raise ValueError(f"LongAlign record {record_id} has only {len(ids)} tokens")
    maximum = len(ids) - int(block_size)
    start = 0 if maximum <= 0 else _stable_hash(seed, record_id + ":window") % (maximum + 1)
    block = ids[start : start + int(block_size)]
    return {"input_ids": block, "labels": list(block), "block_id": f"longalign:{record_id}:{start}"}


def load_longalign_blocks(
    path: str | Path,
    tokenizer,
    *,
    train_count: int,
    holdout_count: int,
    block_size: int,
    seed: int,
    audit: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Dict[str, List[int]]], List[Dict[str, List[int]]]]:
    def records() -> Iterator[Mapping[str, Any]]:
        with Path(path).open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    yield json.loads(line)

    unique_records, dedup_stats = deduplicate_longalign_records(records())
    if audit is not None:
        audit.update(dedup_stats)
    if dedup_stats["duplicate_rows"]:
        print("[longalign] canonicalized duplicate stable IDs: " f"{dedup_stats}")
    train_records, holdout_records = select_longalign_records(
        unique_records,
        train_count=train_count,
        holdout_count=holdout_count,
        seed=seed,
    )
    del unique_records

    def convert(items: Sequence[Mapping[str, Any]]) -> List[Dict[str, List[int]]]:
        blocks = []
        for index, record in enumerate(items):
            record_id = str(record.get("id", index))
            try:
                blocks.append(
                    token_block(
                        render_longalign_record(record, tokenizer),
                        tokenizer,
                        block_size=block_size,
                        seed=seed,
                        record_id=record_id,
                    )
                )
            except ValueError:
                continue
        return blocks

    train = convert(train_records)
    holdout = convert(holdout_records)
    if len(train) < train_count or len(holdout) < holdout_count:
        raise ValueError(
            f"LongAlign tokenization produced too few blocks: "
            f"train={len(train)}/{train_count}, holdout={len(holdout)}/{holdout_count}"
        )
    return train[:train_count], holdout[:holdout_count]


class FixedRatioSchedule:
    """Deterministic 3:1 WikiText/LongAlign index schedule."""

    def __init__(
        self,
        wiki_count: int,
        long_count: int,
        *,
        wiki_per_long: int = 3,
        seed: int = 0,
    ) -> None:
        if wiki_count <= 0 or long_count <= 0 or wiki_per_long <= 0:
            raise ValueError("Mixed schedule requires positive dataset sizes and ratio")
        wiki_gen = torch.Generator().manual_seed(int(seed))
        long_gen = torch.Generator().manual_seed(int(seed) + 1)
        self.wiki_order = torch.randperm(wiki_count, generator=wiki_gen).tolist()
        self.long_order = torch.randperm(long_count, generator=long_gen).tolist()
        self.wiki_per_long = int(wiki_per_long)

    def source_at(self, index: int) -> Tuple[str, int]:
        cycle = self.wiki_per_long + 1
        cycle_index, offset = divmod(int(index), cycle)
        if offset < self.wiki_per_long:
            position = cycle_index * self.wiki_per_long + offset
            return "wiki", self.wiki_order[position % len(self.wiki_order)]
        return "long", self.long_order[cycle_index % len(self.long_order)]
