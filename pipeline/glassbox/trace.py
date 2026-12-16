"""Glass Box trace format, v0.3.

A trace records one conversation between a person, a harness (the app) and a model, at whatever
depth the source allows. Everything the web app shows is derived from a trace.

v0.2 adds what agent harnesses do around the model (all additive; v0.1 traces stay valid): sessions,
tool discovery (including MCP messages), memory reads and writes, context truncation and compaction
with their budget and summary, and model calls the harness makes for itself (`purpose`).

v0.3 (additive) adds what a reader needs to find their way: a `topic`, hand-written `notice` lines that
point at events, token labels for text the harness injects (`memory`, `summary`), and the code version.

These Pydantic models are the source of truth. `python -m glassbox.schema` exports the JSON Schema
in `schema/`, from which the web app's TypeScript types are generated.
"""
from __future__ import annotations

from typing import Annotated, Any, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field

SCHEMA_VERSION = "glassbox-trace/0.3"

Segment = Literal["system", "tools", "user", "assistant", "tool_call", "tool_result", "memory", "summary", "frame"]
"""Which part of the document a token belongs to. `frame` is chat-template markup added by the harness;
`memory` and `summary` are text the harness injected (saved memories, a compaction summary)."""


def _type_is_required(schema: dict, _cls) -> None:
    """Event `type` has a default in Python but must be required in the schema, so TypeScript can narrow on it."""
    if "type" in schema.get("properties", {}):
        req = schema.setdefault("required", [])
        if "type" not in req:
            req.insert(0, "type")


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra=_type_is_required)


class Provenance(_Model):
    kind: Literal["recorded", "live", "imported"]
    source: str = Field(description="What produced the trace, e.g. 'glassbox-recorder 0.1' or 'claude-code transcript'.")
    created: str = Field(description="ISO 8601 timestamp.")
    notes: list[str] = Field(default_factory=list, description="Honesty notes shown to readers, e.g. which data is mocked.")
    commit: Optional[str] = Field(default=None, description="Git commit of the code that recorded the trace.")


class ModelInfo(_Model):
    id: str = Field(description="Model identifier, e.g. 'Qwen/Qwen2.5-1.5B-Instruct'.")
    revision: Optional[str] = None
    parameters: Optional[int] = None
    layers: Optional[int] = None
    attention_heads: Optional[int] = None
    layer_types: Optional[list[str]] = Field(default=None, description="Per-layer kind for hybrid models.")
    vocab_size: Optional[int] = None
    context_window: Optional[int] = None
    open_weights: bool = False


class ToolDef(_Model):
    name: str
    description: str
    parameters: dict[str, Any] = Field(description="JSON Schema of the tool's arguments.")


class Sampling(_Model):
    strategy: Literal["greedy", "sample", "unknown"] = "unknown"
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    top_k: Optional[int] = None
    repetition_penalty: Optional[float] = None
    seed: Optional[int] = None


class ContextPolicy(_Model):
    """What the harness does when the document would exceed its token budget."""
    kind: Literal["none", "truncate", "compact"] = "none"
    budget: Optional[int] = Field(default=None, description="Most tokens the harness lets a document have.")
    summary_prompt: Optional[str] = Field(default=None, description="Instruction used for compaction calls.")


class Harness(_Model):
    name: str = Field(description="The app or harness, e.g. 'Ama (demo chat app)'.")
    system_prompt: Optional[str] = None
    tools: list[ToolDef] = Field(default_factory=list, description="Every tool offered to the model, after discovery.")
    sampling: Sampling = Field(default_factory=Sampling)
    chat_template: Optional[str] = Field(default=None, description="Name of the chat template, if known.")
    context: Optional[ContextPolicy] = None
    memory: bool = Field(default=False, description="Whether the harness keeps memories between sessions.")


class Token(_Model):
    id: Optional[int] = Field(default=None, description="Vocabulary id; absent when the tokenizer is not public.")
    text: str
    segment: Segment


class Alternative(_Model):
    text: str
    id: Optional[int] = None
    logprob: float


class Step(_Model):
    """One generated token and what else the model considered."""
    token: Token
    logprob: Optional[float] = None
    top: list[Alternative] = Field(default_factory=list, description="Top candidates, most likely first; includes the chosen token if it ranked.")


class ModelInput(_Model):
    text: Optional[str] = Field(default=None, description="The exact rendered document, when known.")
    tokens: Optional[list[Token]] = None
    token_count: int
    token_count_estimated: bool = False


class Sample(_Model):
    """An alternative completion of the same input, e.g. for showing randomness."""
    temperature: float
    seed: Optional[int] = None
    max_tokens: Optional[int] = None
    text: str
    truncated: bool = False


class ModelOutput(_Model):
    text: str
    steps: Optional[list[Step]] = None
    stop_reason: Literal["end_turn", "tool_use", "max_tokens", "unknown"] = "unknown"


class Timing(_Model):
    started: Optional[str] = None
    duration_ms: Optional[float] = None


# ---- events -------------------------------------------------------------------------------------

class SessionStart(_Model):
    """A new conversation: the harness starts a fresh message list (only memory carries over)."""
    type: Literal["session_start"] = "session_start"
    id: str
    session: int = Field(description="Session number, starting at 1.")


class McpMessage(_Model):
    """One JSON-RPC message between the harness (MCP client) and an MCP server."""
    direction: Literal["to_server", "from_server"]
    payload: dict[str, Any]


class ToolDiscovery(_Model):
    """The harness learns which tools exist. For MCP servers this is a real exchange (initialize, tools/list)."""
    type: Literal["tool_discovery"] = "tool_discovery"
    id: str
    source: Literal["python", "mock", "mcp", "memory"]
    server: Optional[str] = Field(default=None, description="MCP server name, or the module providing the tools.")
    tools: list[ToolDef]
    messages: list[McpMessage] = Field(default_factory=list)


class MemoryRead(_Model):
    """Saved memories pasted into the document at the start of a session."""
    type: Literal["memory_read"] = "memory_read"
    id: str
    items: list[str]
    injected_into: Literal["system_prompt"] = "system_prompt"


class MemoryWrite(_Model):
    """The harness saved a memory because the model asked it to (with a tool call)."""
    type: Literal["memory_write"] = "memory_write"
    id: str
    tool_call_id: str
    item: str


class UserMessage(_Model):
    type: Literal["user_message"] = "user_message"
    id: str
    text: str


class ModelCall(_Model):
    type: Literal["model_call"] = "model_call"
    id: str
    turn: int = Field(description="Which user turn this call serves, starting at 1.")
    purpose: Literal["reply", "compaction"] = Field(
        default="reply", description="'compaction': the harness asked the model to summarise older messages.")
    session: Optional[int] = None
    input: ModelInput
    output: ModelOutput
    samples: list[Sample] = Field(default_factory=list)
    timing: Optional[Timing] = None


class ToolCall(_Model):
    type: Literal["tool_call"] = "tool_call"
    id: str
    model_call_id: str
    name: str
    arguments: dict[str, Any]
    raw: Optional[str] = Field(default=None, description="The text the model wrote to request the call.")


class ToolResult(_Model):
    type: Literal["tool_result"] = "tool_result"
    id: str
    tool_call_id: str
    content: Any
    mocked: bool = False
    source: Optional[Literal["python", "mock", "mcp", "memory"]] = None
    server: Optional[str] = None
    messages: list[McpMessage] = Field(default_factory=list, description="MCP messages exchanged for this call.")


class AssistantMessage(_Model):
    type: Literal["assistant_message"] = "assistant_message"
    id: str
    model_call_id: str
    text: str


class ContextEvent(_Model):
    type: Literal["context_event"] = "context_event"
    id: str
    kind: Literal["truncation", "compaction"]
    tokens_before: Optional[int] = None
    tokens_after: Optional[int] = None
    budget: Optional[int] = None
    removed_messages: Optional[int] = Field(default=None, description="How many messages left the document.")
    summary: Optional[str] = Field(default=None, description="Compaction: the summary that replaced them.")
    model_call_id: Optional[str] = Field(default=None, description="Compaction: the model call that wrote the summary.")
    note: Optional[str] = None


Event = Annotated[
    Union[SessionStart, ToolDiscovery, MemoryRead, MemoryWrite, UserMessage, ModelCall, ToolCall, ToolResult,
          AssistantMessage, ContextEvent],
    Field(discriminator="type"),
]


class Attachment(_Model):
    """A sidecar file with more detail, loaded only when needed (e.g. model internals)."""
    kind: Literal["internals"]
    path: str = Field(description="Path relative to the trace file.")
    description: Optional[str] = None


class Variant(_Model):
    """This trace is a what-if copy of another, with one thing changed."""
    of: str = Field(description="Id of the original trace.")
    change: str = Field(description="What was changed, in plain words.")
    key: str = Field(description="Short machine key for the change, e.g. 'rain-90'.")


class Notice(_Model):
    """Something worth noticing in a run, written by a person, pointing at the event that shows it."""
    text: str
    event: Optional[str] = Field(default=None, description="Id of the event that shows it.")


class Trace(_Model):
    schema_: Literal["glassbox-trace/0.1", "glassbox-trace/0.2", "glassbox-trace/0.3"] = Field(
        default=SCHEMA_VERSION, alias="schema")
    id: str
    title: str
    topic: Optional[str] = Field(default=None, description="What the run teaches, e.g. 'tools', 'mcp', 'memory', 'context'.")
    notice: list[Notice] = Field(default_factory=list)
    fidelity: Literal[0, 1, 2] = Field(description="0 harness only, 1 + token probabilities, 2 + model internals.")
    provenance: Provenance
    model: ModelInfo
    harness: Harness
    events: list[Event]
    attachments: list[Attachment] = Field(default_factory=list)
    variant: Optional[Variant] = None

    model_config = ConfigDict(extra="forbid", populate_by_name=True)


# ---- internals sidecar (fidelity 2) ---------------------------------------------------------------

INTERNALS_VERSION = "glassbox-internals/0.1"

Guess = tuple[str, float]
"""(token text, log-probability)"""
Source = tuple[int, float]
"""(position in the sequence, attention weight). Positions below the call's input_length are input tokens;
the rest are tokens the model had already written in this call."""


class StepInternals(_Model):
    lens: list[list[Guess]] = Field(description="Logit lens: top guesses read out after each layer. Index 0 is the "
                                                "embedding, index L the final layer (the real output).")
    attention: list[list[Source]] = Field(description="Per layer, the positions this step attended to most "
                                                      "(mean over heads, position 0 excluded as an attention sink).")
    attention_mean: list[Source] = Field(description="Top positions averaged over all layers.")


class CallInternals(_Model):
    model_call_id: str
    input_length: int
    steps: list[StepInternals]


class WordEffect(_Model):
    start: int = Field(description="First token position of the word in the call's input.")
    end: int = Field(description="One past the last token position.")
    text: str
    segment: Segment
    logprob: float = Field(description="Log-probability of the target token with this word removed.")


class Ablation(_Model):
    """Leave-one-out: remove each word of the input in turn and measure the target token's probability."""
    model_call_id: str
    step: int
    target: str
    logprob: float = Field(description="Log-probability of the target with nothing removed.")
    effects: list[WordEffect]


class Internals(_Model):
    schema_: Literal["glassbox-internals/0.1"] = Field(default=INTERNALS_VERSION, alias="schema")
    trace_id: str
    model_id: str
    lens_top_k: int
    attention_top_k: int
    notes: list[str] = Field(default_factory=list)
    calls: list[CallInternals]
    ablations: list[Ablation] = Field(default_factory=list)

    model_config = ConfigDict(extra="forbid", populate_by_name=True)
