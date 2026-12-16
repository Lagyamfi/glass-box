"""Adapter for Qwen chat templates (Qwen2.5, Qwen3, Qwen3.5).

Qwen2.5/3 write tool calls as JSON inside <tool_call> tags; Qwen3.5 uses an XML style
(<function=name><parameter=key>value</parameter></function>). Both are handled.
"""
from __future__ import annotations

from .base import plain
from .tagged import TaggedToolAdapter


class QwenAdapter(TaggedToolAdapter):
    stop_strings = ("<|im_end|>", "<|endoftext|>")
    chat_template_name = "qwen-chatml"
    turn_end = "<|im_end|>"
    tools_start = "# Tools"

    def render(self, messages, tools, generation_prompt=True):
        kw = dict(tools=tools, add_generation_prompt=generation_prompt, tokenize=False)
        messages = plain(messages)
        try:  # Qwen3 and later: switch off the thinking block so the trace shows the plain loop
            return self.tok.apply_chat_template(messages, enable_thinking=False, **kw)
        except TypeError:
            return self.tok.apply_chat_template(messages, **kw)
