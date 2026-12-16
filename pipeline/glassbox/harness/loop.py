"""The agent loop: everything an AI app does around the model, recorded as trace events.

For each user message the harness builds the document (system prompt, tool menu, conversation),
keeps it within the context budget, asks the model to continue it, and if the model wrote tool calls,
runs them and goes round again. The model only ever continues a document.
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone

from ..trace import (AssistantMessage, ContextPolicy, Harness as HarnessInfo, MemoryRead, MemoryWrite, ModelCall,
                     ModelInput, ModelOutput, Sampling, SessionStart, Timing, ToolCall, ToolDef, ToolDiscovery,
                     ToolResult, UserMessage)
from .context import ContextManager
from .memory import Memory
from .model import Model
from .tools import ToolSource


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Harness:
    def __init__(self, model: Model, name: str, system_prompt: str, sources: list[ToolSource] | None = None,
                 context: ContextPolicy | None = None, memory: Memory | None = None, max_rounds: int = 4,
                 log=sys.stderr):
        self.model, self.name, self.base_prompt = model, name, system_prompt
        self.sources = list(sources or []) + ([memory] if memory else [])
        self.context = context or ContextPolicy()
        self.memory, self.max_rounds, self.log = memory, max_rounds, log
        self.events: list = []
        self.tools: list[ToolDef] = []
        self._owner: dict[str, ToolSource] = {}
        self._n: dict[str, int] = {}
        self.turn = 0
        self.session = 0

    # -- ids and output -------------------------------------------------------------------------
    def nid(self, kind: str) -> str:
        self._n[kind] = self._n.get(kind, 0) + 1
        return f"{kind}{self._n[kind]}"

    def info(self) -> HarnessInfo:
        return HarnessInfo(name=self.name, system_prompt=self.base_prompt, tools=self.tools,
                           sampling=Sampling(strategy="greedy", repetition_penalty=1.0),
                           chat_template=self.model.adapter.chat_template_name,
                           context=self.context if self.context.kind != "none" else None,
                           memory=self.memory is not None)

    def _say(self, text: str) -> None:
        if self.log:
            print(text, file=self.log)

    # -- the document -----------------------------------------------------------------------------
    def _menu(self) -> list[dict]:
        return [{"type": "function", "function": t.model_dump()} for t in self.tools]

    def render(self, messages: list[dict], tools: bool = True) -> str:
        return self.model.adapter.render(messages, self._menu() if tools and self.tools else [])

    # -- steps --------------------------------------------------------------------------------------
    def discover(self) -> None:
        for src in self.sources:
            d = src.discover()
            self.events.append(ToolDiscovery(id=self.nid("d"), source=d.source, server=d.server, tools=d.tools,
                                             messages=d.messages))
            for t in d.tools:
                if t.name in self._owner:
                    raise ValueError(f"two tool sources offer {t.name!r}")
                self._owner[t.name] = src
                self.tools.append(t)

    def call_model(self, messages: list[dict], purpose: str = "reply", tools: bool = True) -> ModelCall:
        document = self.render(messages, tools)
        t0, started = time.time(), now_iso()
        out = self.model.complete(document)
        calls = self.model.adapter.parse_tool_calls(out.text) if purpose == "reply" else []
        for s in out.steps:
            s.token.segment = "tool_call" if calls else "assistant"
        toks = self.model.tokens(document, messages)
        mc = ModelCall(
            id=self.nid("m"), turn=self.turn, purpose=purpose, session=self.session or None,
            input=ModelInput(text=document, tokens=toks, token_count=len(toks)),
            output=ModelOutput(text=out.text, steps=out.steps,
                               stop_reason="tool_use" if calls else ("end_turn" if out.hit_end else "max_tokens")),
            timing=Timing(started=started, duration_ms=round((time.time() - t0) * 1000)),
        )
        self.events.append(mc)
        self._say(f"  turn {self.turn} {mc.id} ({purpose}): {len(toks)} in, {len(out.steps)} out: {out.text[:70]!r}")
        return mc

    def _summarise(self, prompt: str, text: str) -> tuple[str, str]:
        mc = self.call_model([{"role": "system", "content": prompt}, {"role": "user", "content": text}],
                             purpose="compaction", tools=False)
        return mc.output.text, mc.id

    def start_session(self) -> list[dict]:
        self.session += 1
        self.events.append(SessionStart(id=self.nid("s"), session=self.session))
        prompt = self.base_prompt
        if self.memory is not None:
            self.events.append(MemoryRead(id=self.nid("mr"), items=list(self.memory.items)))
            if self.memory.items:  # labelled, so the document shows this text as the app's, not the prompt's
                return [{"role": "system", "content": self.memory.system_prompt(prompt),
                         "parts": [{"segment": "memory", "text": self.memory.block()}]}]
        return [{"role": "system", "content": prompt}]

    def user_turn(self, messages: list[dict], text: str) -> list[dict]:
        """One user message through to the answer. Returns the updated message list."""
        self.turn += 1
        messages = messages + [{"role": "user", "content": text}]
        self.events.append(UserMessage(id=self.nid("u"), text=text))
        ctx = ContextManager(self.context, lambda ms: self.model.count(self.render(ms)), self._summarise)
        adapter = self.model.adapter
        for _ in range(self.max_rounds):
            fitted = ctx.fit(messages, "c?")
            if fitted.event:
                fitted.event.id = self.nid("c")
                self.events.append(fitted.event)
                messages = fitted.messages
            mc = self.call_model(messages)
            calls = adapter.parse_tool_calls(mc.output.text)
            if not calls:
                messages = messages + [{"role": "assistant", "content": mc.output.text}]
                self.events.append(AssistantMessage(id=self.nid("a"), model_call_id=mc.id, text=mc.output.text))
                return messages
            messages = messages + [adapter.tool_call_message(calls)]
            for c in calls:
                tc = ToolCall(id=self.nid("tc"), model_call_id=mc.id, name=c.name or "unknown", arguments=c.arguments,
                              raw=c.raw)
                self.events.append(tc)
                src = self._owner.get(tc.name)
                if src is None:
                    result = ToolResult(id=self.nid("tr"), tool_call_id=tc.id,
                                        content={"error": f"no tool named {tc.name}"})
                else:
                    o = src.call(tc.name, tc.arguments)
                    result = ToolResult(id=self.nid("tr"), tool_call_id=tc.id, content=o.content, mocked=o.mocked,
                                        source=o.source, server=o.server, messages=o.messages)
                self.events.append(result)
                if src is not None and src is self.memory and isinstance(result.content, dict) and "saved" in result.content:
                    self.events.append(MemoryWrite(id=self.nid("mw"), tool_call_id=tc.id, item=result.content["saved"]))
                messages = messages + [adapter.tool_result_message(tc.name, json.dumps(result.content))]
        self._say(f"  turn {self.turn}: stopped after {self.max_rounds} tool rounds")
        return messages

    def run(self, sessions: list[list[str]]) -> list:
        """Run sessions of user messages. Each session starts a fresh document; only memory carries over."""
        try:
            self.discover()
            for turns in sessions:
                messages = self.start_session()
                for text in turns:
                    messages = self.user_turn(messages, text)
        finally:
            for src in self.sources:
                src.close()
        return self.events
