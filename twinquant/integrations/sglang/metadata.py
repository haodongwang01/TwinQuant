"""Host-only packed execution metadata, read once at the model boundary."""
from collections import Counter
from dataclasses import dataclass


@dataclass(frozen=True)
class BatchMetadata:
    phase: str
    valid_rows: int
    physical_rows: int
    chunk_lengths: tuple[int, ...]
    long_prefill: bool
    fallback: str

    @classmethod
    def from_forward_batch(cls, batch, physical_rows):
        # Do not call is_extend(): in SGLang it also includes mixed/speculative modes.
        mode = batch.forward_mode.name
        if mode not in ("EXTEND", "DECODE", "MIXED", "IDLE"):
            raise ValueError(f"Unsupported TwinQuant execution mode: {mode}")
        n = getattr(batch, "global_num_token_non_padded_cpu", None)
        if type(n) is not int or not 0 <= n <= physical_rows:
            raise ValueError("Missing or invalid CPU valid-token count")
        if mode == "IDLE":
            if n:
                raise ValueError("Idle batch contains valid tokens")
            return cls("idle", 0, physical_rows, (), False, "idle")
        if mode == "DECODE":
            if n > batch.batch_size:
                raise ValueError("Decode valid rows exceed request count")
            return cls("decode", n, physical_rows, (1,) * n, False, "decode")
        lengths = getattr(batch, "extend_seq_lens_cpu", None)
        if not isinstance(lengths, (list, tuple)) or any(type(x) is not int or x < 0 for x in lengths):
            raise ValueError("Expected host uncached chunk lengths")
        if len(lengths) != batch.batch_size:
            raise ValueError("Uncached lengths disagree with batch size")
        # Stage A has no graph padding. A future padded capture must supply explicit
        # real request counts; do not silently infer them from tensor capacity.
        if sum(lengths) != n:
            raise ValueError("Uncached chunk lengths disagree with valid packed tokens")
        lengths = tuple(lengths)
        eligible = mode == "EXTEND" and bool(lengths) and min(lengths) >= 1024
        reason = "eligible" if eligible else ("mixed" if mode == "MIXED" else "short_chunk")
        return cls("prefill", n, physical_rows, lengths, eligible, reason)


class DispatchStats:
    """CPU call counters; eligibility is never presented as an actual kernel hit."""
    def __init__(self):
        self.counts = Counter()

    def record(self, metadata, policy):
        self.counts["calls"] += 1
        self.counts["valid_tokens"] += metadata.valid_rows
        self.counts["padding_rows"] += metadata.physical_rows - metadata.valid_rows
        self.counts[f"phase.{metadata.phase}"] += 1
        self.counts[f"eligibility.{metadata.fallback}"] += 1
        self.counts[f"requested_policy.{policy}"] += 1
        self.counts["fallback.stage_a_strict"] += 1

    def snapshot(self):
        return dict(self.counts)
