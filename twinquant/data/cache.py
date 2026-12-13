"""Offline Hugging Face dataset and model cache configuration."""

from typing import Optional, Dict
import os


def setup_hf_cache_env(
    cache_root: str,
    *,
    datasets_cache: str = "",
    transformers_cache: str = "",
    offline: bool = False,
    hf_endpoint: Optional[str] = None,
) -> Dict[str, str]:
    """
    Return env vars that force HF transformers/datasets to use a fixed cache directory.
    Callers apply these variables before importing datasets or transformers.
    """
    cache_root = os.path.abspath(cache_root)
    os.makedirs(cache_root, exist_ok=True)

    if not transformers_cache:
        transformers_cache = os.path.join(cache_root, "transformers")
    if not datasets_cache:
        datasets_cache = os.path.join(cache_root, "datasets")

    transformers_cache = os.path.abspath(transformers_cache)
    datasets_cache = os.path.abspath(datasets_cache)
    os.makedirs(transformers_cache, exist_ok=True)
    os.makedirs(datasets_cache, exist_ok=True)

    env_update = {
        # HF cache
        "TRANSFORMERS_CACHE": transformers_cache,
        "HF_DATASETS_CACHE": datasets_cache,
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "HF_HUB_DISABLE_SYMLINKS_WARNING": "1",
    }

    if hf_endpoint:
        env_update["HF_ENDPOINT"] = hf_endpoint

    if offline:
        env_update["HF_DATASETS_OFFLINE"] = "1"
        env_update["TRANSFORMERS_OFFLINE"] = "1"
        env_update["HF_HUB_OFFLINE"] = "1"

    return env_update
