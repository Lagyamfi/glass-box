"""Shared logic for chat templates that wrap tool calls in <tool_call> tags.

Qwen and Granite both describe tools inside the system turn and expect the model to answer with
<tool_call>{"name": ..., "arguments": {...}}</tool_call>; they differ only in their turn markers and
in the sentence that opens the tool menu. Subclasses set those two strings.
"""
from __future__ import annotations

import json
import re

from .base import Adapter, ParsedToolCall, Span


class TaggedToolAdapter(Adapter):
    #: text that closes a turn in the rendered document
    turn_end: str = ""
    #: text the template puts at the start of its tool menu (inside the system turn)
    tools_start: str = ""

    def spans(self, text, messages):
        out: list[Span] = []
        pos = 0

        def find(label: str, needle: str, start: int) -> int:
            if not needle:
                return start
            i = text.find(needle, start)
            if i < 0:
                return start
            out.append(Span(label, i, i + len(needle)))
            return i + len(needle)

        system = next((m["content"] for m in messages if m["role"] == "system"), None)
        if system:
            pos = find("system", system, pos)
        # The tool menu: from the template's tool heading to the end of the system turn.
        ts = text.find(self.tools_start) if self.tools_start else -1
        if ts >= 0:
            te = text.find(self.turn_end, ts)
            out.append(Span("tools", ts, te if te >= 0 else len(text)))
            pos = max(pos, te if te >= 0 else pos)

        for m in messages:
            role = m["role"]
            if role == "system":
                continue
            if role == "user":
                pos = find("user", m["content"], pos)
            elif role == "assistant" and m.get("tool_calls"):
                for _ in m["tool_calls"]:
                    i = text.find("<tool_call>", pos)
                    if i < 0:
                        break
                    j = text.find("</tool_call>", i)
                    j = (j + len("</tool_call>")) if j >= 0 else len(text)
                    out.append(Span("tool_call", i, j))
                    pos = j
            elif role == "assistant":
                pos = find("assistant", m.get("content") or "", pos)
            elif role == "tool":
                pos = find("tool_result", m["content"], pos)
        return sorted(out, key=lambda s: s.start)

    def parse_tool_calls(self, text):
        calls = []
        for body in re.findall(r"<tool_call>(.*?)(?:</tool_call>|$)", text, re.S):
            body = body.strip()
            try:
                j = json.loads(body)
                args = j.get("arguments", {})
                if isinstance(args, str):
                    args = json.loads(args)
                calls.append(ParsedToolCall(j.get("name"), args, body))
                continue
            except (json.JSONDecodeError, AttributeError):
                pass
            m = re.search(r"<function=([\w\-.]+)>", body)  # Qwen3.5's XML style
            if m:
                params = dict(re.findall(r"<parameter=(\w+)>\s*(.*?)\s*</parameter>", body, re.S))
                calls.append(ParsedToolCall(m.group(1), params, body))
            else:
                calls.append(ParsedToolCall(None, {}, body))
        return calls
