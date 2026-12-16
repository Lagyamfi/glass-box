"""Model adapters: everything that differs between model families lives here.

An adapter turns harness messages into the exact document a model reads, finds which parts of that
document are which (system prompt, tool menu, user turn, ...), and parses tool calls out of what the
model writes. It has no torch dependency, so it can be unit-tested without a model.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol


@dataclass
class Span:
    label: str
    start: int
    end: int


@dataclass
class ParsedToolCall:
    name: str | None
    arguments: dict[str, Any]
    raw: str


class Tokenizer(Protocol):
    def apply_chat_template(self, messages: list[dict], **kw: Any) -> str: ...


class Adapter:
    """Base adapter. Subclasses override the template-specific pieces."""

    #: strings that end an assistant turn in the rendered text
    stop_strings: tuple[str, ...] = ()
    chat_template_name: str = "unknown"

    def __init__(self, tokenizer: Tokenizer):
        self.tok = tokenizer

    # -- rendering ----------------------------------------------------------------------------
    def render(self, messages: list[dict], tools: list[dict], generation_prompt: bool = True) -> str:
        return self.tok.apply_chat_template(plain(messages), tools=tools, add_generation_prompt=generation_prompt,
                                            tokenize=False)

    def clean_output(self, text: str) -> str:
        for s in self.stop_strings:
            text = text.split(s)[0]
        return text.strip()

    # -- understanding the document -----------------------------------------------------------
    def spans(self, text: str, messages: list[dict]) -> list[Span]:
        """Character spans of each labelled part of a rendered document. Unlabelled text is 'frame'."""
        raise NotImplementedError

    def parse_tool_calls(self, text: str) -> list[ParsedToolCall]:
        raise NotImplementedError

    def tool_call_message(self, calls: list[ParsedToolCall]) -> dict:
        """The assistant message that records the model's tool calls in the conversation."""
        return {"role": "assistant", "content": "", "tool_calls": [
            {"type": "function", "function": {"name": c.name, "arguments": c.arguments}} for c in calls]}

    def tool_result_message(self, name: str, content: str) -> dict:
        return {"role": "tool", "name": name, "content": content}


def label_tokens(offsets: list[tuple[int, int]], spans: list[Span]) -> list[str]:
    """Label each token by the span its first character falls in; 'frame' if none.

    Spans may nest (saved memories inside the system prompt): the innermost one wins."""
    ordered = sorted(spans, key=lambda s: s.start)
    labels = []
    for start, _end in offsets:
        lab = "frame"
        for s in ordered:
            if s.start > start:
                break
            if start < s.end:
                lab = s.label  # a later-starting span that still contains the token is nested deeper
        labels.append(lab)
    return labels


HARNESS_KEYS = ("segment", "parts")
"""Message keys the harness adds for labelling only; they are removed before a chat template sees the message.
`segment` relabels a whole message (a compaction summary sent as a user turn); `parts` lists stretches of a
message to label separately, as [{"segment": "memory", "text": "..."}]."""


def plain(messages: list[dict]) -> list[dict]:
    """Messages without the harness's labelling keys, ready for a chat template."""
    return [{k: v for k, v in m.items() if k not in HARNESS_KEYS} for m in messages]
