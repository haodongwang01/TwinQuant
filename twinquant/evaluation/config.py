"""Official PPL and zero-shot configuration; independent of training."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from twinquant.paths import PROJECT_ROOT, DEFAULT_BEST_MODEL, DEFAULT_DATA_CACHE

AUTO_BATCH_CANDIDATES = (1, 2, 4, 8, 16, 32, 64)
AUTO_BATCH_POLICY = "preset_descending"


def parse_sample_shard(value):
    """Validate the public INDEX/COUNT option without importing evaluation code."""
    try:
        index, count = map(int, value.split("/"))
    except (ValueError, AttributeError):
        raise ValueError("sample-shard must be zero-based INDEX/COUNT") from None
    if count <= 0 or not 0 <= index < count:
        raise ValueError("Invalid sample-shard INDEX/COUNT")
    return (index, count)


def parse_batch_size(value):
    """Parse a positive fixed batch or automatic selection from seven presets."""
    text = str(value)
    if text == "auto":
        return text
    if text.isdecimal() and int(text) > 0:
        return int(text)
    raise ValueError("batch-size must be a positive integer or auto; auto:N is no longer supported")


@dataclass(frozen=True)
class EvalConfig:
    """Configuration for official PPL and zero-shot evaluation."""

    model_path: Path = DEFAULT_BEST_MODEL
    model_type: str = "auto"
    runtime: str = "native"
    attention_backend: str | None = None
    prefill_attention_backend: str | None = None
    decode_attention_backend: str | None = None
    sglang_python: str | None = None
    sglang_execution_profile: str = "eager"
    sglang_development: bool = False
    sglang_chunk_size: int = 1024
    sglang_r1_fusion: str = "auto"
    device: str = "cuda:0"
    dtype: str = "auto"
    batch_size: int | str = "auto"
    parallel: str = "auto"
    max_length: int = 4096
    tasks: str = "wikitext,arc_easy,arc_challenge,hellaswag,piqa,lambada_openai,winogrande"
    output_path: Path = PROJECT_ROOT / "results/evaluation.json"
    data_cache: Path = DEFAULT_DATA_CACHE
    offline: bool = True
    log_samples: bool = False
    sample_shard: str | None = None
    sample_ids: Path | None = None
    limit: float | None = None
    model_family: str = "auto"
    gpus: str | None = None

    def __post_init__(self):
        object.__setattr__(self, "batch_size", parse_batch_size(self.batch_size))
        if self.parallel not in ("auto", "data", "layer"):
            raise ValueError("parallel must be auto, data or layer")
