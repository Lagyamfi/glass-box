"""Adapter for IBM Granite 4.0 chat templates.

Turns look like <|start_of_role|>role<|end_of_role|>...<|end_of_text|>. Tools are listed inside the
system turn, calls are JSON inside <tool_call> tags, and tool results come back in a *user* turn
wrapped in <tool_response> tags.
"""
from __future__ import annotations

from .tagged import TaggedToolAdapter


class GraniteAdapter(TaggedToolAdapter):
    stop_strings = ("<|end_of_text|>",)
    chat_template_name = "granite-4.0"
    turn_end = "<|end_of_text|>"
    tools_start = "You are a helpful assistant with access to the following tools"
