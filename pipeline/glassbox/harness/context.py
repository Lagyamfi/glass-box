"""Keeping the document inside a token budget: what harnesses do when a conversation gets long.

Messages are grouped into *exchanges*: a user message and everything that follows it (tool calls,
tool results, the answer) up to the next user message. Exchanges are removed whole, oldest first, so a
tool call is never separated from its result. The current exchange is always kept.

- truncate: drop the oldest exchanges until the document fits.
- compact: ask the model to summarise the older exchanges, and replace them with that summary.
  The summarising call is itself a model call, recorded in the trace with purpose "compaction".
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Callable

from ..trace import ContextEvent, ContextPolicy

DEFAULT_SUMMARY_PROMPT = (
    "Summarise the conversation below so you can continue it later without the full text. Keep names, "
    "places, dates, numbers, decisions and anything the user asked you to remember. Use at most five "
    "short bullet points.")
SUMMARY_PREFIX = "Summary of the conversation so far (written by the assistant to save space):\n"


def exchanges(messages: list[dict]) -> list[tuple[int, int]]:
    """(start, end) index ranges of each exchange, after the system message."""
    starts = [i for i, m in enumerate(messages) if m["role"] == "user"]
    return [(s, starts[k + 1] if k + 1 < len(starts) else len(messages)) for k, s in enumerate(starts)]


def transcript(messages: list[dict]) -> str:
    """Older messages as plain text, for the summarising call."""
    lines = []
    for m in messages:
        if m["role"] == "user":
            lines.append(f"User: {m['content']}")
        elif m["role"] == "assistant" and m.get("tool_calls"):
            for c in m["tool_calls"]:
                f = c["function"]
                lines.append(f"Assistant called {f['name']}({json.dumps(f['arguments'])})")
        elif m["role"] == "assistant":
            lines.append(f"Assistant: {m['content']}")
        elif m["role"] == "tool":
            lines.append(f"Tool result ({m.get('name', 'tool')}): {m['content']}")
    return "\n".join(lines)


@dataclass
class Fitted:
    messages: list[dict]
    event: ContextEvent | None = None


class ContextManager:
    def __init__(self, policy: ContextPolicy, count: Callable[[list[dict]], int],
                 summarise: Callable[[str, str], tuple[str, str]] | None = None):
        """`count(messages)` gives the rendered document's tokens; `summarise(prompt, text)` makes a
        compaction model call and returns (summary, model call id)."""
        self.policy, self.count, self.summarise = policy, count, summarise

    def fit(self, messages: list[dict], event_id: str) -> Fitted:
        budget = self.policy.budget
        if self.policy.kind == "none" or not budget:
            return Fitted(messages)
        before = self.count(messages)
        if before <= budget:
            return Fitted(messages)
        groups = exchanges(messages)
        if len(groups) < 2:  # only the current exchange: nothing the harness may remove
            return Fitted(messages, ContextEvent(id=event_id, kind="truncation", tokens_before=before, tokens_after=before,
                                                 budget=budget, removed_messages=0,
                                                 note="Over budget, but only the current exchange is left."))
        if self.policy.kind == "truncate":
            out = messages
            removed = 0
            while self.count(out) > budget and len(exchanges(out)) > 1:
                s, e = exchanges(out)[0]
                out = out[:s] + out[e:]
                removed += e - s
            return Fitted(out, ContextEvent(id=event_id, kind="truncation", tokens_before=before,
                                            tokens_after=self.count(out), budget=budget, removed_messages=removed))
        # compact: everything before the current exchange becomes one summary message
        cut = groups[-1][0]
        old = messages[1:cut]
        summary, call_id = self.summarise(self.policy.summary_prompt or DEFAULT_SUMMARY_PROMPT, transcript(old))
        out = [messages[0], {"role": "user", "content": SUMMARY_PREFIX + summary, "segment": "summary"}, *messages[cut:]]
        after = self.count(out)
        note = None
        if after > budget:  # recorded, not hidden: a summary can be longer than what it replaced
            note = "Still over budget after compaction." if after < before else "Compaction made the document longer."
        return Fitted(out, ContextEvent(id=event_id, kind="compaction", tokens_before=before, tokens_after=after,
                                        budget=budget, removed_messages=len(old), summary=summary,
                                        model_call_id=call_id, note=note))
