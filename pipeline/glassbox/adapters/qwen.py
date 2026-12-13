"""Adapter for Qwen chat templates (Qwen2.5, Qwen3, Qwen3.5).

Qwen2.5/3 write tool calls as JSON inside <tool_call> tags; Qwen3.5 uses an XML style
(<function=name><parameter=key>value</parameter></function>). Both are handled.
"""
from __future__ import annotations

import json
import re

from .base import Adapter, ParsedToolCall, Span


class QwenAdapter(Adapter):
    stop_strings = ("<|im_end|>", "<|endoftext|>")
    chat_template_name = "qwen-chatml"

    def render(self, messages, tools, generation_prompt=True):
        kw = dict(tools=tools, add_generation_prompt=generation_prompt, tokenize=False)
        try:  # Qwen3 and later: switch off the thinking block so the trace shows the plain loop
            return self.tok.apply_chat_template(messages, enable_thinking=False, **kw)
        except TypeError:
            return self.tok.apply_chat_template(messages, **kw)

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
        # The tool menu: from the "# Tools" heading to the end of the system turn.
        ts = text.find("# Tools")
        if ts >= 0:
            te = text.find("<|im_end|>", ts)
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
            m = re.search(r"<function=([\w\-.]+)>", body)
            if m:
                params = dict(re.findall(r"<parameter=(\w+)>\s*(.*?)\s*</parameter>", body, re.S))
                calls.append(ParsedToolCall(m.group(1), params, body))
            else:
                calls.append(ParsedToolCall(None, {}, body))
        return calls


def adapter_for(model_id: str, tokenizer) -> Adapter:
    if "qwen" in model_id.lower():
        return QwenAdapter(tokenizer)
    raise ValueError(f"No Glass Box adapter for {model_id} yet; add one in glassbox/adapters/.")
