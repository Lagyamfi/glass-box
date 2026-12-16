"""Trace format tests: round trips, validation, schema export, and checked-in traces."""
import json
import pathlib

import pytest
from pydantic import ValidationError

from glassbox.schema import schema
from glassbox.trace import Internals, Trace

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


TRACES = sorted(p for p in (ROOT / "traces").glob("*.json") if not p.name.endswith(".internals.json") and p.name != "index.json")
INTERNALS = sorted((ROOT / "traces").glob("*.internals.json"))


def test_checked_in_internals_schema_matches_models():
    on_disk = json.loads((ROOT / "schema" / "internals.schema.json").read_text())
    assert on_disk == schema("internals")


@pytest.mark.parametrize("path", TRACES, ids=lambda p: p.name)
def test_checked_in_traces_validate(path):
    t = Trace.model_validate_json(path.read_text())
    ids = [e.id for e in t.events]
    assert len(ids) == len(set(ids)), "event ids must be unique"
    known = set(ids)
    for e in t.events:
        if e.type in ("tool_call", "tool_result", "assistant_message", "memory_write"):
            assert getattr(e, "model_call_id", None) or getattr(e, "tool_call_id", None), f"{e.id} has no link"
        for ref in ("model_call_id", "tool_call_id"):
            if getattr(e, ref, None) is not None:  # optional on some events (e.g. truncation has no model call)
                assert getattr(e, ref) in known, f"{e.id} points at missing {ref}"
    for e in t.events:
        if e.type == "model_call" and e.input.tokens is not None:
            assert len(e.input.tokens) == e.input.token_count
            if e.input.text is not None:
                assert "".join(tok.text for tok in e.input.tokens) == e.input.text

    for att in t.attachments:
        assert (path.parent / att.path).exists(), f"missing attachment {att.path}"
    if t.variant:
        assert t.id == f"{t.variant.of}--{t.variant.key}"
        assert (path.parent / f"{t.variant.of}.json").exists(), "variant points at a missing original"


@pytest.mark.parametrize("path", INTERNALS, ids=lambda p: p.name)
def test_internals_match_their_trace(path):
    ins = Internals.model_validate_json(path.read_text())
    trace = Trace.model_validate_json((path.parent / f"{ins.trace_id}.json").read_text())
    calls = {e.id: e for e in trace.events if e.type == "model_call"}
    layers = trace.model.layers
    for ci in ins.calls:
        call = calls[ci.model_call_id]
        assert ci.input_length == call.input.token_count
        assert len(ci.steps) == len(call.output.steps)
        agree = 0
        for k, (st, rec) in enumerate(zip(ci.steps, call.output.steps)):
            assert len(st.lens) == layers + 1 and len(st.attention) == layers
            seq_len = ci.input_length + k  # positions the step could see
            assert all(0 < pos < seq_len for layer in st.attention for pos, _ in layer)
            agree += st.lens[-1][0][0] == rec.token.text
        assert agree >= 0.95 * len(ci.steps), "final-layer lens should reproduce the recorded tokens"
    for ab in ins.ablations:
        call = calls[ab.model_call_id]
        assert ab.target == call.output.steps[ab.step].token.text
        assert all(0 <= e.start < e.end <= call.input.token_count for e in ab.effects)


def test_index_is_up_to_date():
    from glassbox.index import build
    on_disk = json.loads((ROOT / "traces" / "index.json").read_text())
    assert on_disk == build(ROOT / "traces"), "traces/index.json is stale: run `python -m glassbox.index ../traces`"


def test_checked_in_internals_reproduce_the_recording():
    """The logit lens's last layer is the model's real output: same top token, same probability."""
    from glassbox.internals import MAX_FINAL_GAP, check_final_layer
    from glassbox.trace import Internals

    for path in TRACES:
        t = Trace.model_validate_json(path.read_text())
        for a in t.attachments:
            if a.kind != "internals":
                continue
            ins = Internals.model_validate_json((path.parent / a.path).read_text())
            calls = {e.id: e for e in t.events if e.type == "model_call"}
            for ci in ins.calls:
                agree, worst = check_final_layer(ci, calls[ci.model_call_id])
                assert agree == len(ci.steps), f"{path.name} {ci.model_call_id}: top tokens differ"
                assert worst <= MAX_FINAL_GAP, f"{path.name} {ci.model_call_id}: probabilities differ by {worst:.3f}"


def test_notice_lines_point_at_real_events_and_quote_real_text():
    """What a person wrote about a run must hold in the run: events exist, quoted phrases occur."""
    import re

    for path in TRACES:
        t = Trace.model_validate_json(path.read_text())
        known = {e.id for e in t.events}
        said = json.dumps([e.model_dump() for e in t.events], ensure_ascii=False)
        for n in t.notice:
            assert n.event is None or n.event in known, f"{path.name}: no event {n.event!r}"
            for phrase in re.findall(r"“([^”]+)”", n.text):
                assert phrase in said, f"{path.name}: “{phrase}” does not occur in the run"
        if path.parent.name == "traces" and not t.variant:
            assert t.topic and t.notice, f"{path.name}: a base run needs a topic and notice lines"
