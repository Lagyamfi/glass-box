"""What the harness needs from a model: render a document, count its tokens, and write a reply.

`LocalModel` runs a Hugging Face model with transformers, recording the top candidates at every step.
Anything else with the same methods (a scripted model in tests, later an API) can stand in for it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from ..adapters import Adapter, adapter_for, label_tokens
from ..trace import Alternative, ModelInfo, Step, Token

TOP_K = 12


@dataclass
class Completion:
    text: str
    steps: list[Step]
    hit_end: bool


class Model(Protocol):
    adapter: Adapter

    def info(self) -> ModelInfo: ...
    def tokens(self, document: str, messages: list[dict]) -> list[Token]: ...
    def count(self, document: str) -> int: ...
    def complete(self, document: str, temperature: float | None = None, max_new: int | None = None) -> Completion: ...


class LocalModel:
    def __init__(self, model_id: str, dtype: str = "fp32", max_new_tokens: int = 160, loaded=None):
        from ..model import load

        lm = loaded or load(model_id, dtype, eager_attention=False)
        self.torch = lm.torch
        self.model_id = model_id
        self.tok = lm.tok
        self.model = lm.model
        self.adapter = adapter_for(model_id, self.tok)
        self.max_new = max_new_tokens
        self.end_ids = {i for i in [self.tok.eos_token_id, *[self.tok.convert_tokens_to_ids(s) for s in self.adapter.stop_strings]]
                        if isinstance(i, int) and i >= 0}

    def info(self) -> ModelInfo:
        cfg = getattr(self.model.config, "text_config", self.model.config)
        return ModelInfo(
            id=self.model_id,
            revision=getattr(self.model.config, "_commit_hash", None),
            parameters=sum(p.numel() for p in self.model.parameters()),
            layers=cfg.num_hidden_layers,
            attention_heads=cfg.num_attention_heads,
            layer_types=lt if (lt := getattr(cfg, "layer_types", None)) and len(set(lt)) > 1 else None,  # only for hybrids
            vocab_size=len(self.tok),
            context_window=getattr(cfg, "max_position_embeddings", None),
            open_weights=True,
        )

    def tokens(self, document: str, messages: list[dict]) -> list[Token]:
        enc = self.tok(document, return_offsets_mapping=True, add_special_tokens=False)
        labels = label_tokens(enc["offset_mapping"], self.adapter.spans(document, messages))
        return [Token(id=i, text=document[a:b], segment=lab)
                for i, (a, b), lab in zip(enc["input_ids"], enc["offset_mapping"], labels)]

    def count(self, document: str) -> int:
        return len(self.tok(document, add_special_tokens=False)["input_ids"])

    def complete(self, document: str, temperature: float | None = None, max_new: int | None = None) -> Completion:
        """Greedy (temperature None) or sampled generation, recording the top-k at every step."""
        torch = self.torch
        ids = self.tok(document, return_tensors="pt", add_special_tokens=False)["input_ids"].to(self.model.device)
        steps, chosen = [], []
        hit_end = False
        with torch.no_grad():
            out = self.model(ids, use_cache=True)
            past, logits = out.past_key_values, out.logits[0, -1]
            for _ in range(max_new or self.max_new):
                logp = torch.log_softmax(logits.float(), -1)
                if temperature:
                    nxt = int(torch.multinomial(torch.softmax(logits.float() / temperature, -1), 1).item())
                else:
                    nxt = int(torch.argmax(logp))
                top = torch.topk(logp, TOP_K)
                steps.append(Step(
                    token=Token(id=nxt, text=self.tok.decode([nxt]), segment="assistant"),
                    logprob=round(float(logp[nxt]), 5),
                    top=[Alternative(text=self.tok.decode([int(i)]), id=int(i), logprob=round(float(v), 5))
                         for v, i in zip(top.values, top.indices)],
                ))
                if nxt in self.end_ids:
                    hit_end = True
                    break
                chosen.append(nxt)
                out = self.model(torch.tensor([[nxt]], device=self.model.device), past_key_values=past, use_cache=True)
                past, logits = out.past_key_values, out.logits[0, -1]
        return Completion(self.adapter.clean_output(self.tok.decode(chosen)), steps, hit_end)
