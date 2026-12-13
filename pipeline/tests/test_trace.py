"""Trace format tests: round trips, validation, schema export, and checked-in traces."""
import json
import pathlib

import pytest
from pydantic import ValidationError

from glassbox.schema import schema
from glassbox.trace import Trace

ROOT = pathlib.Path(__file__).resolve().parents[2]


def minimal(**over):
    t = {
        "schema": "glassbox-trace/0.1", "id": "t", "title": "T", "fidelity": 0,
        "provenance": {"kind": "imported", "source": "test", "created": "2026-12-13T00:00:00+00:00"},
        "model": {"id": "unknown"},
        "harness": {"name": "test app"},
        "events": [
            {"type": "user_message", "id": "u1", "text": "Hi"},
            {"type": "model_call", "id": "m1", "turn": 1,
             "input": {"token_count": 12, "token_count_estimated": True},
             "output": {"text": "Hello!", "stop_reason": "end_turn"}},
            {"type": "assistant_message", "id": "a1", "model_call_id": "m1", "text": "Hello!"},
        ],
    }
    t.update(over)
    return t


def test_minimal_level0_trace_validates_and_round_trips():
    t = Trace.model_validate(minimal())
    again = json.loads(t.model_dump_json(by_alias=True, exclude_none=True))
    assert again["schema"] == "glassbox-trace/0.1"
    assert Trace.model_validate(again) == t


def test_unknown_fields_are_rejected():
    with pytest.raises(ValidationError):
        Trace.model_validate(minimal(extra_field=1))


def test_unknown_event_type_is_rejected():
    bad = minimal()
    bad["events"].append({"type": "telepathy", "id": "x"})
    with pytest.raises(ValidationError):
        Trace.model_validate(bad)


def test_checked_in_schema_matches_models():
    on_disk = json.loads((ROOT / "schema" / "trace.schema.json").read_text())
    assert on_disk == schema(), "schema/trace.schema.json is stale: run `python -m glassbox.schema > ../schema/trace.schema.json`"


@pytest.mark.parametrize("path", sorted((ROOT / "traces").glob("*.json")), ids=lambda p: p.name)
def test_checked_in_traces_validate(path):
    t = Trace.model_validate_json(path.read_text())
    ids = [e.id for e in t.events]
    assert len(ids) == len(set(ids)), "event ids must be unique"
    known = set(ids)
    for e in t.events:
        for ref in ("model_call_id", "tool_call_id"):
            if hasattr(e, ref):
                assert getattr(e, ref) in known, f"{e.id} points at missing {ref}"
    for e in t.events:
        if e.type == "model_call" and e.input.tokens is not None:
            assert len(e.input.tokens) == e.input.token_count
            if e.input.text is not None:
                assert "".join(tok.text for tok in e.input.tokens) == e.input.text
