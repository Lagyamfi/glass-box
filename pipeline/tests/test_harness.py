"""The harness without a real model: a scripted model and a fake Granite-style chat template.

Covers the tool loop, tool sources (Python, mock, MCP), context truncation and compaction, and memory
across sessions, and checks that what the harness records is a valid trace.
"""
import json
import sys

import pytest

from glassbox.adapters import GraniteAdapter
from glassbox.harness import Harness, Memory, MockTools, PythonTools
from glassbox.harness.context import SUMMARY_PREFIX
from glassbox.harness.model import Completion
from glassbox.trace import ContextPolicy, ModelInfo, Provenance, Step, Token, ToolDef, Trace

WEATHER = ToolDef(name="get_weather_forecast", description="Get the weather forecast for a city on a given date.",
                  parameters={"type": "object", "properties": {"city": {"type": "string"}, "date": {"type": "string"}},
                              "required": ["city", "date"]})


class Template:
    """Enough of Granite's chat template for the harness: roles, tool menu, tool calls and results."""

    def apply_chat_template(self, messages, tools=None, add_generation_prompt=True, tokenize=False):
        assert not any("segment" in m or "parts" in m for m in messages), "labelling keys must not reach the template"
        out = []
        for m in messages:
            if m["role"] == "system":
                body = m["content"]
                if tools:
                    body += "\n\nYou are a helpful assistant with access to the following tools.<tools>" + json.dumps(tools) + "</tools>"
                out.append(f"<|start_of_role|>system<|end_of_role|>{body}<|end_of_text|>\n")
            elif m["role"] == "assistant" and m.get("tool_calls"):
                calls = "".join(f"<tool_call>{json.dumps(c['function'])}</tool_call>" for c in m["tool_calls"])
                out.append(f"<|start_of_role|>assistant<|end_of_role|>{calls}<|end_of_text|>\n")
            elif m["role"] == "tool":
                out.append(f"<|start_of_role|>user<|end_of_role|><tool_response>{m['content']}</tool_response><|end_of_text|>\n")
            else:
                out.append(f"<|start_of_role|>{m['role']}<|end_of_role|>{m['content']}<|end_of_text|>\n")
        if add_generation_prompt:
            out.append("<|start_of_role|>assistant<|end_of_role|>")
        return "".join(out)


class Scripted:
    """Replies come from a script; a reply may be a function of the document. Tokens are words."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.adapter = GraniteAdapter(Template())
        self.documents: list[str] = []

    def info(self):
        return ModelInfo(id="scripted")

    def tokens(self, document, messages):
        return [Token(id=i, text=w, segment="frame") for i, w in enumerate(document.split())]

    def count(self, document):
        return len(document.split())

    def complete(self, document, temperature=None, max_new=None):
        self.documents.append(document)
        reply = self.replies.pop(0)
        text = reply(document) if callable(reply) else reply
        steps = [Step(token=Token(id=i, text=w, segment="assistant"), logprob=0.0) for i, w in enumerate(text.split())]
        return Completion(text, steps, True)


def call(name, **args):
    return f'<tool_call>{json.dumps({"name": name, "arguments": args})}</tool_call>'


def types(events):
    return [e.type for e in events]


def as_trace(h: Harness, events) -> Trace:
    t = Trace(id="t", title="t", fidelity=1, provenance=Provenance(kind="recorded", source="test", created="2026-12-15T00:00:00+00:00"), model=h.model.info(),
              harness=h.info(), events=events)
    return Trace.model_validate_json(t.model_dump_json(by_alias=True))


def test_tool_loop_with_mocked_results():
    model = Scripted([call("get_weather_forecast", city="Accra", date="2026-12-14"), "Sunny, no umbrella."])
    mocks = {"get_weather_forecast": {"key": "city", "results": {"accra": {"chance_of_rain": "5%"}}}}
    h = Harness(model, "demo", "You are Ama.", [MockTools([WEATHER], mocks)], log=None)
    events = h.run([["Will it rain in Accra tomorrow?"]])
    assert types(events) == ["tool_discovery", "session_start", "user_message", "model_call", "tool_call",
                             "tool_result", "model_call", "assistant_message"]
    result = events[5]
    assert result.mocked and result.source == "mock" and result.content == {"chance_of_rain": "5%"}
    assert "<tool_response>" in model.documents[1] and "5%" in model.documents[1]
    assert events[3].output.stop_reason == "tool_use" and events[6].output.stop_reason == "end_turn"
    assert as_trace(h, events).harness.tools[0].name == "get_weather_forecast"


def test_python_tool_and_unknown_tool():
    def add(a: int, b: int) -> int:
        """Add two numbers."""
        return a + b

    model = Scripted([call("add", a=2, b=3) + call("divide", a=1, b=0), "5."])
    h = Harness(model, "demo", "Calculator.", [PythonTools([add])], log=None)
    events = h.run([["2 + 3?"]])
    results = [e for e in events if e.type == "tool_result"]
    assert results[0].content == 5 and results[0].source == "python" and not results[0].mocked
    assert results[1].content == {"error": "no tool named divide"}
    assert h.tools[0].parameters["properties"] == {"a": {"type": "integer"}, "b": {"type": "integer"}}


def test_truncation_drops_whole_old_exchanges():
    mocks = {"get_weather_forecast": {"key": "city", "results": {}, "default": {"chance_of_rain": "5%"}}}
    replies = [call("get_weather_forecast", city="Accra", date="d"), "Answer one.", "Answer two.", "Answer three."]
    model = Scripted(replies)
    h = Harness(model, "demo", "Sys.", [MockTools([WEATHER], mocks)], context=ContextPolicy(kind="truncate", budget=60),
                log=None)
    events = h.run([["First question about Accra?", "Second question here?", "Third question now?"]])
    cut = [e for e in events if e.type == "context_event"]
    assert cut and all(c.kind == "truncation" and c.tokens_after <= 60 < c.tokens_before for c in cut)
    last = model.documents[-1]
    assert "First question" not in last and "Third question" in last
    assert "<tool_response>" not in last  # the first exchange's tool result went with its tool call


def test_compaction_is_a_recorded_model_call():
    long_answer = "Accra will be sunny tomorrow with hazy Harmattan skies, a high of 32 and a low of 24, " * 3
    model = Scripted([long_answer, "- User asked about Accra; it is sunny.", "Kumasi too."])
    h = Harness(model, "demo", "Sys.", context=ContextPolicy(kind="compact", budget=40), log=None)
    events = h.run([["Weather in Accra tomorrow please?", "And Kumasi?"]])
    c = next(e for e in events if e.type == "context_event")
    summary_call = next(e for e in events if e.type == "model_call" and e.purpose == "compaction")
    assert c.kind == "compaction" and c.model_call_id == summary_call.id and c.summary.startswith("- User asked")
    assert "User: Weather in Accra tomorrow please?" in summary_call.input.text
    assert "<tools>" not in summary_call.input.text
    assert SUMMARY_PREFIX.splitlines()[0] in model.documents[-1] and "And Kumasi?" in model.documents[-1]
    assert c.removed_messages == 2 and c.tokens_after <= 40 < c.tokens_before and c.note is None
    as_trace(h, events)


def test_compaction_that_does_not_help_is_noted():
    model = Scripted(["Sunny.", "- The user asked about the weather in Accra tomorrow and the answer was sunny.", "Ok."])
    h = Harness(model, "demo", "Sys.", context=ContextPolicy(kind="compact", budget=4), log=None)
    events = h.run([["Accra?", "Kumasi?"]])
    c = next(e for e in events if e.type == "context_event")
    assert c.tokens_after > c.tokens_before and c.note == "Compaction made the document longer."


def test_memory_carries_over_sessions_but_nothing_else():
    model = Scripted([call("remember", fact="Lives in Kumasi"), "Noted.", "Kumasi it is."])
    h = Harness(model, "demo", "Sys.", memory=Memory(), log=None)
    events = h.run([["I live in Kumasi."], ["Where do I live?"]])
    reads = [e for e in events if e.type == "memory_read"]
    assert [r.items for r in reads] == [[], ["Lives in Kumasi"]]
    assert [e.item for e in events if e.type == "memory_write"] == ["Lives in Kumasi"]
    second_session = model.documents[-1]
    assert "- Lives in Kumasi" in second_session and "I live in Kumasi." not in second_session
    assert [e.session for e in events if e.type == "session_start"] == [1, 2]
    as_trace(h, events)


@pytest.mark.skipif(sys.version_info < (3, 10), reason="MCP SDK needs Python 3.10+")
def test_mcp_server_discovery_and_call(tmp_path):
    pytest.importorskip("mcp")
    from glassbox.harness.mcp import python_server

    fixture = tmp_path / "weather.json"
    fixture.write_text(json.dumps({"accra": {"city": "Accra", "chance_of_rain": "5%"}}))
    server = python_server("glassbox.servers.weather", env={"GLASSBOX_WEATHER_FIXTURE": str(fixture)})
    model = Scripted([call("get_weather_forecast", city="Accra", date="2026-12-14"), "Dry."])
    h = Harness(model, "demo", "Sys.", [server], log=None)
    events = h.run([["Rain in Accra?"]])
    d = events[0]
    assert d.source == "mcp" and d.server == "weather"
    methods = [m.payload.get("method") for m in d.messages if m.direction == "to_server"]
    assert methods == ["initialize", "notifications/initialized", "tools/list"]
    assert d.tools[0].parameters["properties"]["city"] == {"type": "string", "description": "City name"}
    r = next(e for e in events if e.type == "tool_result")
    assert r.source == "mcp" and r.content["chance_of_rain"] == "5%" and r.content["source"] == "fixture"
    assert [m.payload.get("method") for m in r.messages if m.direction == "to_server"] == ["tools/call"]
    as_trace(h, events)
