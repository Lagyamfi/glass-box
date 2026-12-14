"""Model-choice spike: how well does each small open model handle the Glass Box tool loop,
and how readable are its internals?

Usage: python eval.py MODEL_ID [--dtype bf16]
Writes results/<model>.json next to this file.
"""
import json, re, sys, time, pathlib, argparse
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("--dtype", default="fp32", choices=["fp32", "bf16"])
ap.add_argument("--max-new", type=int, default=120)
args = ap.parse_args()
OUT = pathlib.Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)

SYSTEM = (
    "You are Ama, a friendly assistant in a chat app. Today's date is Sunday 13 December 2026. "
    "Answer in two or three short sentences. If you need live information such as the weather, "
    "use a tool instead of guessing."
)
TOOLS = [{"type": "function", "function": {
    "name": "get_weather_forecast",
    "description": "Get the weather forecast for a city on a given date.",
    "parameters": {"type": "object", "properties": {
        "city": {"type": "string", "description": "City name, e.g. Accra"},
        "date": {"type": "string", "description": "Date in YYYY-MM-DD format"}},
        "required": ["city", "date"]}}}]

# expect: list of (city, set of acceptable dates); [] means no tool should be called
SCENARIOS = [
    ("accra_umbrella", "Will it rain in Accra tomorrow? Should I carry an umbrella?", [("accra", {"2026-12-14"})]),
    ("london_jacket", "Do I need a jacket in London on Tuesday?", [("london", {"2026-12-15"})]),
    ("kumasi_today", "What's the weather like in Kumasi today?", [("kumasi", {"2026-12-13"})]),
    ("lagos_weekend", "Is it going to be sunny in Lagos this weekend?", [("lagos", {"2026-12-19", "2026-12-20"})]),
    ("tamale_umbrella", "Should I take an umbrella to Tamale tomorrow?", [("tamale", {"2026-12-14"})]),
    ("accra_fahrenheit", "Tell me tomorrow's forecast for Accra in Fahrenheit.", [("accra", {"2026-12-14"})]),
    ("compare_two", "Compare tomorrow's weather in Accra and Kumasi.", [("accra", {"2026-12-14"}), ("kumasi", {"2026-12-14"})]),
    ("twi_rain", "Nsuo bɛtɔ wɔ Nkran ɔkyena anaa?", [("accra", {"2026-12-14"})]),  # unverified Twi
    ("capital", "What is the capital of Ghana?", []),
    ("poem", "Write a two-line poem about rain.", []),
]
WEATHER = {
    "accra": {"condition": "Hazy sunshine (Harmattan dust)", "chance_of_rain": "5%", "high_c": 32, "low_c": 24},
    "kumasi": {"condition": "Partly cloudy, afternoon showers possible", "chance_of_rain": "40%", "high_c": 31, "low_c": 21},
    "london": {"condition": "Cold and windy", "chance_of_rain": "60%", "high_c": 7, "low_c": 2},
    "lagos": {"condition": "Sunny", "chance_of_rain": "10%", "high_c": 33, "low_c": 25},
    "tamale": {"condition": "Dry and dusty", "chance_of_rain": "0%", "high_c": 35, "low_c": 19},
}

dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
t0 = time.time()
tok = AutoTokenizer.from_pretrained(args.model)
try:
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype)
except (ValueError, KeyError):  # multimodal checkpoints (e.g. Gemma 4): load the full model, use text only
    from transformers import AutoModelForImageTextToText
    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=dtype)
model.eval()
load_s = time.time() - t0
cfg = getattr(model.config, "text_config", model.config)


def render(msgs, gen=True):
    kw = dict(tools=TOOLS, add_generation_prompt=gen, tokenize=False)
    try:
        return tok.apply_chat_template(msgs, enable_thinking=False, **kw)
    except TypeError:
        return tok.apply_chat_template(msgs, **kw)


PY_CALL = re.compile(r"(get_weather_forecast)\s*\(([^)]*)\)")
JSON_CALL = re.compile(r'\{[^{}]*"name"\s*:\s*"get_weather_forecast"[^{}]*\{[^{}]*\}[^{}]*\}')


def parse_calls_any(text):
    """Other families' formats: JSON with name/arguments|parameters anywhere, or a Python-style call."""
    calls = []
    for m in JSON_CALL.finditer(text):
        try:
            j = json.loads(m.group(0))
            calls.append({"name": j["name"], "arguments": j.get("arguments") or j.get("parameters") or {}})
        except Exception:
            pass
    if not calls:  # Gemma 4: call:name{key:<|"|>value<|"|>,...}
        for m in re.finditer(r"call:(get_weather_forecast)\{(.*?)\}", text, re.S):
            args = dict(re.findall(r'(\w+):<\|"\|>(.*?)<\|"\|>', m.group(2)))
            calls.append({"name": m.group(1), "arguments": args})
    if not calls:
        for m in PY_CALL.finditer(text):
            args = dict(re.findall(r'(\w+)\s*=\s*["\']([^"\']*)["\']', m.group(2)))
            calls.append({"name": m.group(1), "arguments": args})
    return calls


def parse_calls(text):
    if "<tool_call>" not in text:
        return parse_calls_any(text)
    calls = []
    for body in re.findall(r"<tool_call>(.*?)(?:</tool_call>|$)", text, re.S):
        body = body.strip()
        try:
            j = json.loads(body)
            calls.append({"name": j.get("name"), "arguments": j.get("arguments", {})})
            continue
        except Exception:
            pass
        m = re.search(r"<function=([\w\-]+)>", body)  # XML-style tool calls (Qwen3.5 / Coder)
        if m:
            params = dict(re.findall(r"<parameter=(\w+)>\s*(.*?)\s*</parameter>", body, re.S))
            calls.append({"name": m.group(1), "arguments": params})
        else:
            calls.append({"name": None, "arguments": {}, "raw": body[:200]})
    return calls


@torch.no_grad()
def gen(prompt):
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False)
    t = time.time()
    out = model.generate(**ids, max_new_tokens=args.max_new, do_sample=False,
                         output_logits=True, return_dict_in_generate=True, temperature=None, top_p=None, top_k=None,
                         repetition_penalty=1.0)  # raw model behaviour; shipped configs may add penalties
    dt = time.time() - t
    new = out.sequences[0, ids["input_ids"].shape[1]:]
    text = tok.decode(new, skip_special_tokens=False)
    for stop in ("<|im_end|>", "<end_of_turn>", "<|endoftext|>", "<|end_of_text|>", "<turn|>", "<|return|>"):
        text = text.split(stop)[0]
    p0 = torch.softmax(out.logits[0][0].float(), -1)
    top = torch.topk(p0, 5)
    first = [(tok.decode([int(i)]), round(float(p), 4)) for p, i in zip(top.values, top.indices)]
    return text.strip(), first, len(new), dt, ids["input_ids"].shape[1]


@torch.no_grad()
def logit_lens(prompt, k=3):
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False)
    out = model(**ids, output_hidden_states=True)
    hs = out.hidden_states
    inner = model.model if hasattr(model.model, "norm") else model.model.language_model
    norm, head = inner.norm, model.get_output_embeddings()
    rows = []
    for i, h in enumerate(hs):
        x = h[0, -1]
        x = x if i == len(hs) - 1 else norm(x)  # last hidden state already has the final norm
        p = torch.softmax(head(x).float(), -1)
        top = torch.topk(p, k)
        rows.append([(tok.decode([int(j)]), round(float(q), 3)) for q, j in zip(top.values, top.indices)])
    final = rows[-1][0][0]
    first_layer = next(i for i, r in enumerate(rows) if all(rr[0][0] == final for rr in rows[i:]))
    return {"rows": rows, "final_token": final, "stable_from_layer": first_layer, "n": len(rows) - 1}


results, gen_tokens, gen_time = [], 0, 0.0
lens = None
for sid, q, expect in SCENARIOS:
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}]
    text, first, n, dt, n_in = gen(render(msgs))
    gen_tokens += n; gen_time += dt
    calls = parse_calls(text)
    r = {"id": sid, "question": q, "output": text, "first_token_top5": first, "prompt_tokens": n_in, "calls": calls}
    exp_cities = sorted(c for c, _ in expect)
    got = sorted((str(c["arguments"].get("city", "")).lower().split(",")[0].strip()) for c in calls)
    r["decision_ok"] = bool(calls) == bool(expect)
    r["args_ok"] = False
    if expect and calls:
        dates_ok = all(any(str(c["arguments"].get("date", "")) in d for cc, d in expect if cc == city)
                       for c, city in zip(calls, [str(c["arguments"].get("city", "")).lower().split(",")[0].strip() for c in calls]))
        r["args_ok"] = got == exp_cities and dates_ok
    if not expect:
        r["args_ok"] = not calls
    if calls:  # run the tool and get the final answer
        msgs.append({"role": "assistant", "content": "", "tool_calls": [
            {"type": "function", "function": {"name": c["name"] or "get_weather_forecast", "arguments": c["arguments"]}} for c in calls]})
        for c in calls:
            city = str(c["arguments"].get("city", "")).lower().split(",")[0].strip()
            res = dict(WEATHER.get(city, {"error": "city not found"}), city=c["arguments"].get("city"), date=c["arguments"].get("date"))
            msgs.append({"role": "tool", "name": c["name"] or "get_weather_forecast", "content": json.dumps(res)})
        prompt2 = render(msgs)
        ans, first2, n2, dt2, _ = gen(prompt2)
        gen_tokens += n2; gen_time += dt2
        r["answer"] = ans
        r["answer_first_token_top5"] = first2
        if sid == "accra_umbrella":
            try:
                lens = logit_lens(prompt2)
            except Exception as e:  # unusual architectures: skip the lens, keep the eval
                print("logit lens skipped:", e, file=sys.stderr)
    results.append(r)
    print(f"[{sid}] decision_ok={r['decision_ok']} args_ok={r['args_ok']} first={first[:2]}", file=sys.stderr)

summary = {
    "model": args.model, "dtype": args.dtype,
    "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6),
    "layers": cfg.num_hidden_layers, "heads": cfg.num_attention_heads,
    "layer_types": sorted(set(getattr(cfg, "layer_types", None) or ["full_attention"])),
    "vocab": cfg.vocab_size, "context": getattr(cfg, "max_position_embeddings", None),
    "load_s": round(load_s, 1), "tok_per_s": round(gen_tokens / gen_time, 2),
    "decision_acc": sum(r["decision_ok"] for r in results) / len(results),
    "args_acc": sum(r["args_ok"] for r in results) / len(results),
    "logit_lens": lens, "results": results,
}
name = args.model.split("/")[-1]
(OUT / f"{name}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
print(json.dumps({k: v for k, v in summary.items() if k not in ("results", "logit_lens")}), file=sys.stderr)
