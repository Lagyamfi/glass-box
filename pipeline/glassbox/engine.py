"""The Glass Box engine: every GPU-side operation, behind one small API.

Hosting shells (a Hugging Face Space, an HTTP server in a container on a cluster) only translate
requests into these calls. To move to another host, write another thin shell; nothing here changes.
Inputs and outputs are the trace formats in glassbox.trace.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

from . import __version__
from .trace import Ablation, Internals, Trace

# Limits that keep a public endpoint from being used as a free general-purpose chatbot.
MAX_TURNS = 3
MAX_TURN_CHARS = 500
MAX_SYSTEM_CHARS = 2000
MAX_TRACE_TOKENS = 4000


class EngineError(ValueError):
    """A request the engine refuses (too large, malformed). Shells map this to a 4xx response."""


@dataclass
class EngineInfo:
    engine_version: str
    model: str
    device: str
    capabilities: list[str]
    limits: dict


class Engine:
    def __init__(self, model_id: str | None = None, dtype: str | None = None, device: str | None = None):
        from .internals import Lens
        from .model import load
        from .record import Recorder

        self.model_id = model_id or os.environ.get("GLASSBOX_MODEL", "ibm-granite/granite-4.0-1b")
        self.dtype = dtype or os.environ.get("GLASSBOX_DTYPE", "bf16")
        self.loaded = load(self.model_id, self.dtype, device or os.environ.get("GLASSBOX_DEVICE"), eager_attention=True)
        self.recorder = Recorder(self.model_id, self.dtype, loaded=self.loaded)
        self.lens = Lens(self.model_id, self.dtype, loaded=self.loaded)

    def info(self) -> EngineInfo:
        return EngineInfo(
            engine_version=__version__, model=self.model_id, device=str(self.loaded.device),
            capabilities=["record", "internals", "ablate"],
            limits={"max_turns": MAX_TURNS, "max_turn_chars": MAX_TURN_CHARS, "max_trace_tokens": MAX_TRACE_TOKENS},
        )

    # -- operations ---------------------------------------------------------------------------
    def record(self, scenario: dict, variant: str | None = None) -> Trace:
        from .record import apply_variant

        check_scenario(scenario)
        if variant:
            scenario = apply_variant(scenario, variant)
        return self.recorder.run(scenario)

    def internals(self, trace: Trace, focus: list[str] | None = None) -> Internals:
        from .internals import compute

        self._check_trace(trace)
        return compute(self.lens, trace, focus or [])

    def ablate(self, trace: Trace, call_id: str, step: int) -> Ablation:
        self._check_trace(trace)
        call = next((e for e in trace.events if e.type == "model_call" and e.id == call_id), None)
        if call is None:
            raise EngineError(f"no model call {call_id!r} in trace")
        if not 0 <= step < len(call.output.steps or []):
            raise EngineError(f"step {step} out of range for {call_id}")
        return self.lens.ablation(call, step)

    def _check_trace(self, trace: Trace) -> None:
        if trace.model.id != self.model_id:
            raise EngineError(f"trace was recorded with {trace.model.id}; this engine runs {self.model_id}")
        for e in trace.events:
            if e.type == "model_call":
                if not e.input.tokens or e.input.tokens[0].id is None:
                    raise EngineError("trace has no token ids; it cannot be replayed")
                if e.input.token_count > MAX_TRACE_TOKENS:
                    raise EngineError(f"model call {e.id} is longer than {MAX_TRACE_TOKENS} tokens")


PUBLIC_HARNESS_KEYS = {"name", "system_prompt", "tools", "context"}


def check_scenario(s: dict) -> None:
    turns = s.get("turns")
    if not isinstance(turns, list) or not turns or not all(isinstance(t, str) for t in turns):
        raise EngineError("scenario.turns must be a non-empty list of strings")
    if len(turns) > MAX_TURNS or any(len(t) > MAX_TURN_CHARS for t in turns):
        raise EngineError(f"at most {MAX_TURNS} turns of up to {MAX_TURN_CHARS} characters")
    # Scenarios from visitors may not name code to run (python tools, MCP servers) or start several sessions.
    unsafe = set(s.get("harness", {})) - PUBLIC_HARNESS_KEYS
    if unsafe:
        raise EngineError(f"harness keys not allowed here: {', '.join(sorted(unsafe))}")
    if "sessions" in s:
        raise EngineError("scenario.sessions is not allowed here; use turns")
    if len(s.get("harness", {}).get("system_prompt", "")) > MAX_SYSTEM_CHARS:
        raise EngineError(f"system prompt is longer than {MAX_SYSTEM_CHARS} characters")
