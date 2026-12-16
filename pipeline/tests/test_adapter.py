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


# ---- Granite 4.0 ---------------------------------------------------------------------------------
from glassbox.adapters import GraniteAdapter, adapter_for  # noqa: E402

G = GraniteAdapter(FakeTok())

# Rendered by ibm-granite/granite-4.0-1b's own chat template (tool menu shortened).
GDOC = (
    "<|start_of_role|>system<|end_of_role|>SYS PROMPT\n\n"
    "You are a helpful assistant with access to the following tools. You may call one or more tools."
    "<tools>{}</tools><|end_of_text|>\n"
    "<|start_of_role|>user<|end_of_role|>Hello?<|end_of_text|>\n"
    "<|start_of_role|>assistant<|end_of_role|><tool_call>\n{\"name\": \"f\", \"arguments\": {}}\n</tool_call><|end_of_text|>\n"
    "<|start_of_role|>user<|end_of_role|>\n<tool_response>\n{\"ok\": 1}\n</tool_response><|end_of_text|>\n"
    "<|start_of_role|>assistant<|end_of_role|>"
)


def test_granite_spans_cover_each_part_in_order():
    spans = G.spans(GDOC, MSGS)
    assert [s.label for s in spans] == ["system", "tools", "user", "tool_call", "tool_result"]
    tools = next(s for s in spans if s.label == "tools")
    assert GDOC[tools.start:tools.end].startswith("You are a helpful assistant with access")
    assert GDOC[tools.end:].startswith("<|end_of_text|>")


def test_granite_parses_and_cleans():
    [c] = G.parse_tool_calls('<tool_call>\n{"name": "get_weather_forecast", "arguments": {"city": "Kumasi"}}\n</tool_call>')
    assert c.name == "get_weather_forecast" and c.arguments == {"city": "Kumasi"}
    assert G.clean_output("It will be sunny.<|end_of_text|>junk") == "It will be sunny."


def test_adapter_for_picks_family():
    assert isinstance(adapter_for("ibm-granite/granite-4.0-1b", FakeTok()), GraniteAdapter)
    assert isinstance(adapter_for("Qwen/Qwen3-4B", FakeTok()), QwenAdapter)
    try:
        adapter_for("meta-llama/Llama-3.2-1B", FakeTok())
    except ValueError:
        pass
    else:
        raise AssertionError("unknown family must fail loudly")


# ---- text the harness injects gets its own label ---------------------------------------------------

def test_memory_and_summary_are_labelled_as_the_apps_text():
    memory = "Things you remember about the user from earlier conversations:\n- Lives in Kumasi"
    summary = "Summary of the conversation so far (written by the assistant to save space):\n- Trip on 19 December"
    msgs = [
        {"role": "system", "content": "SYS PROMPT\n\n" + memory, "parts": [{"segment": "memory", "text": memory}]},
        {"role": "user", "content": summary, "segment": "summary"},
        {"role": "user", "content": "Who am I travelling with?"},
    ]
    doc = (f"<|start_of_role|>system<|end_of_role|>SYS PROMPT\n\n{memory}<|end_of_text|>\n"
           f"<|start_of_role|>user<|end_of_role|>{summary}<|end_of_text|>\n"
           "<|start_of_role|>user<|end_of_role|>Who am I travelling with?<|end_of_text|>\n"
           "<|start_of_role|>assistant<|end_of_role|>")
    spans = G.spans(doc, msgs)
    assert sorted(s.label for s in spans) == ["memory", "summary", "system", "user"]
    # one "token" per character: every character of the injected text carries the app's label, nothing else does
    labels = label_tokens([(i, i + 1) for i in range(len(doc))], spans)
    at = lambda needle: set(labels[doc.index(needle): doc.index(needle) + len(needle)])
    assert at(memory) == {"memory"} and at(summary) == {"summary"}
    assert at("SYS PROMPT") == {"system"} and at("Who am I travelling with?") == {"user"}
    assert labels.count("memory") == len(memory) and labels.count("summary") == len(summary)
