"""Load a model once and share it between the recorder and the internals tools."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class Loaded:
    model_id: str
    tok: Any
    model: Any
    torch: Any

    @property
    def device(self):
        return self.model.device


def default_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load(model_id: str, dtype: str = "fp32", device: str | None = None, eager_attention: bool = True) -> Loaded:
    """Eager attention lets the internals tools read attention weights; it is slower but exact."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    kw = {"dtype": torch.bfloat16 if dtype == "bf16" else torch.float32}
    if eager_attention:
        kw["attn_implementation"] = "eager"
    model = AutoModelForCausalLM.from_pretrained(model_id, **kw)
    model.to(device or default_device())
    model.eval()
    return Loaded(model_id, tok, model, torch)
