"""Register a model adapter to extend the public training/evaluation entries."""

from .base import ModelAdapter, ModelLayout
from .qwen import QwenAdapter
from .llama import LlamaAdapter
from .qwen_moe import QwenMoeAdapter

__all__ = [
    "ModelAdapter",
    "ModelLayout",
    "families",
    "get_adapter",
    "register_adapter",
    "resolve_adapter",
]

_REGISTRY = {}


def register_adapter(adapter):
    if not isinstance(adapter, ModelAdapter) or not adapter.family or adapter.family in _REGISTRY:
        raise ValueError("Adapter must have a unique, nonempty family name")
    _REGISTRY[adapter.family] = adapter


def families():
    return tuple(_REGISTRY)


def get_adapter(family):
    try:
        return _REGISTRY[family]
    except KeyError:
        raise ValueError(
            f"Unsupported model family {family!r}; registered families: {families()}"
        ) from None


def resolve_adapter(config, requested="auto"):
    adapter = get_adapter(config.model_type if requested == "auto" else requested)
    adapter.layout(config)
    adapter.validate_attention(config)
    return adapter


register_adapter(QwenAdapter())
register_adapter(LlamaAdapter())
register_adapter(QwenMoeAdapter())
