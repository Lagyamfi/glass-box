"""Adapter tests that need no model: tool-call parsing, document segmentation, token labelling."""
from glassbox.adapters import QwenAdapter, Span, label_tokens


class FakeTok:
    def apply_chat_template(self, messages, **kw):
        raise AssertionError("not used")


A = QwenAdapter(FakeTok())


def test_parse_json_tool_call():
    text = '<tool_call>\n{"name": "get_weather_forecast", "arguments": {"city": "Accra", "date": "2026-12-14"}}\n</tool_call>'
    [c] = A.parse_tool_calls(text)
    assert c.name == "get_weather_forecast"
    assert c.arguments == {"city": "Accra", "date": "2026-12-14"}


def test_parse_xml_tool_call():
    text = "<tool_call>\n<function=get_weather_forecast>\n<parameter=city>\nKumasi\n</parameter>\n<parameter=date>\n2026-12-14\n</parameter>\n</function>\n</tool_call>"
    [c] = A.parse_tool_calls(text)
    assert c.name == "get_weather_forecast"
    assert c.arguments == {"city": "Kumasi", "date": "2026-12-14"}


def test_parse_two_calls_and_string_arguments():
    text = ('<tool_call>{"name": "f", "arguments": "{\\"city\\": \\"Accra\\"}"}</tool_call>'
            '<tool_call>{"name": "f", "arguments": {"city": "Kumasi"}}</tool_call>')
    calls = A.parse_tool_calls(text)
    assert [c.arguments["city"] for c in calls] == ["Accra", "Kumasi"]


def test_plain_answer_has_no_calls():
    assert A.parse_tool_calls("According to the forecast it will be sunny.") == []


def test_unparseable_call_is_kept_raw():
    [c] = A.parse_tool_calls("<tool_call>not json</tool_call>")
    assert c.name is None and c.raw == "not json"


DOC = (
    "<|im_start|>system\nSYS PROMPT\n\n# Tools\n\nYou may call...<tools>{}</tools><|im_end|>\n"
    "<|im_start|>user\nHello?<|im_end|>\n"
    "<|im_start|>assistant\n<tool_call>\n{\"name\": \"f\"}\n</tool_call><|im_end|>\n"
    "<|im_start|>user\n<tool_response>\n{\"ok\": 1}\n</tool_response><|im_end|>\n"
    "<|im_start|>assistant\n"
)
MSGS = [
    {"role": "system", "content": "SYS PROMPT"},
    {"role": "user", "content": "Hello?"},
    {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "f", "arguments": {}}}]},
    {"role": "tool", "name": "f", "content": '{"ok": 1}'},
]


def test_spans_cover_each_part_in_order():
    spans = A.spans(DOC, MSGS)
    labels = [s.label for s in spans]
    assert labels == ["system", "tools", "user", "tool_call", "tool_result"]
    text = {s.label: DOC[s.start:s.end] for s in spans}
    assert text["system"] == "SYS PROMPT"
    assert text["tools"].startswith("# Tools") and text["tools"].endswith("</tools>")
    assert text["user"] == "Hello?"
    assert text["tool_call"].startswith("<tool_call>") and text["tool_call"].endswith("</tool_call>")
    assert text["tool_result"] == '{"ok": 1}'


def test_label_tokens_uses_first_character():
    spans = [Span("system", 0, 5), Span("user", 10, 15)]
    offsets = [(0, 2), (2, 6), (6, 10), (10, 12), (14, 18), (18, 20)]
    assert label_tokens(offsets, spans) == ["system", "system", "frame", "user", "user", "frame"]


def test_apply_variant_swaps_tool_result_and_links_back():
    import json, pathlib
    from glassbox.record import apply_variant
    sc = json.loads((pathlib.Path(__file__).parents[1] / "scenarios" / "accra-umbrella.json").read_text())
    v = apply_variant(sc, "rain-90")
    assert v["id"] == "accra-umbrella--rain-90"
    assert v["variant"] == {"of": "accra-umbrella", "change": sc["variants"][1]["change"], "key": "rain-90"}
    assert v["mock_tools"]["get_weather_forecast"]["results"]["accra"]["chance_of_rain"] == "90%"
    assert v["turns"] == sc["turns"][:1] and "samples" not in v
    assert sc["mock_tools"]["get_weather_forecast"]["results"]["accra"]["chance_of_rain"] == "5%"  # original untouched


def test_words_group_tokens_by_whitespace_and_segment():
    from glassbox.internals import words
    from glassbox.trace import Token
    toks = [Token(text=t, segment=s) for t, s in [
        ("<|im_start|>", "frame"), ("Hello", "user"), (" wor", "user"), ("ld", "user"), ("?", "user"),
        ("<|im_end|>", "frame"), ("5", "tool_result"), ("%", "tool_result")]]
    assert words(toks) == [(1, 2), (2, 5), (6, 8)]
