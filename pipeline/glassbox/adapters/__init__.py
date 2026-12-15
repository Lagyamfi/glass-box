from .base import Adapter, ParsedToolCall, Span, label_tokens
from .granite import GraniteAdapter
from .qwen import QwenAdapter

__all__ = ["Adapter", "ParsedToolCall", "Span", "label_tokens", "QwenAdapter", "GraniteAdapter", "adapter_for"]

_FAMILIES = {"qwen": QwenAdapter, "granite": GraniteAdapter}


def adapter_for(model_id: str, tokenizer) -> Adapter:
    """Pick the adapter by model family, from the model id (e.g. 'ibm-granite/granite-4.0-1b')."""
    name = model_id.lower().rsplit("/", 1)[-1]
    for family, cls in _FAMILIES.items():
        if name.startswith(family):
            return cls(tokenizer)
    raise ValueError(f"No Glass Box adapter for {model_id} yet; add one in glassbox/adapters/.")
