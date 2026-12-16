"""Memory between sessions, the way chat apps do it: notes the app saves and pastes back in.

The model gets a `remember` tool. When it calls it, the harness stores the note. At the start of each
later session the harness adds the saved notes to the system prompt. The model itself keeps nothing:
its weights do not change, and each session starts from a fresh document.
"""
from __future__ import annotations

from ..trace import ToolDef
from .tools import Discovery, Outcome, ToolSource

REMEMBER = ToolDef(
    name="remember",
    description="Save a short fact about the user so you can use it in future conversations.",
    parameters={"type": "object", "properties": {"fact": {"type": "string", "description": "The fact to save"}},
                "required": ["fact"]},
)
HEADING = "Things you remember about the user from earlier conversations:"


class Memory(ToolSource):
    source = "memory"

    def __init__(self, items: list[str] | None = None):
        self.items: list[str] = list(items or [])

    def discover(self) -> Discovery:
        return Discovery([REMEMBER], self.source)

    def call(self, name, arguments):
        fact = str(arguments.get("fact", "")).strip()
        if not fact:
            return Outcome({"error": "nothing to remember"}, self.source)
        self.items.append(fact)
        return Outcome({"saved": fact}, self.source)

    def block(self) -> str:
        """The text the harness appends to the system prompt; empty when nothing is saved."""
        if not self.items:
            return ""
        return HEADING + "\n" + "\n".join(f"- {i}" for i in self.items)

    def system_prompt(self, base: str) -> str:
        """The system prompt for a new session, with saved memories appended."""
        return base + "\n\n" + self.block() if self.items else base
