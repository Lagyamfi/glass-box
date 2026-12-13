"""Run a small open model through a real tool-use conversation and record everything
the Glass Box page needs: exact prompt text, token pieces, per-token top candidates,
tool calls, and token counts. Output: data/run.json
"""
import json, re, sys, time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
TOPK = 12          # candidates stored per generated token
TOPK_FEATURED = 40 # candidates stored for steps used in the temperature demo
MAX_NEW = 160
torch.manual_seed(0)

SYSTEM = (
    "You are Ama, a friendly assistant in a chat app. Today's date is Sunday 13 December 2026. "
    "Answer in two or three short sentences. If you need live information such as the weather, "
    "use a tool instead of guessing."
)
TOOLS = [{
    "type": "function",
    "function": {
        "name": "get_weather_forecast",
        "description": "Get the weather forecast for a city on a given date.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "City name, e.g. Accra"},
                "date": {"type": "string", "description": "Date in YYYY-MM-DD format"},
            },
            "required": ["city", "date"],
        },
    },
}]

# Mocked tool results (labelled as such on the page). December is Harmattan season.
WEATHER = {
    "accra": {"city": "Accra", "date": "2026-12-14", "condition": "Hazy sunshine (Harmattan dust)",
              "chance_of_rain": "5%", "high_c": 32, "low_c": 24},
    "kumasi": {"city": "Kumasi", "date": "2026-12-14", "condition": "Partly cloudy, afternoon showers possible",
               "chance_of_rain": "40%", "high_c": 31, "low_c": 21},
}

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32)
model.eval()
END_IDS = {tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id}


def render(messages, gen=True):
    return tok.apply_chat_template(messages, tools=TOOLS, add_generation_prompt=gen, tokenize=False)


def pieces(text):
    """Token pieces with char offsets, so the page can colour them by segment."""
    enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
    return [{"id": i, "t": text[a:b], "s": a, "e": b} for i, (a, b) in zip(enc["input_ids"], enc["offset_mapping"])]


def segments(text, messages):
    """Character spans for the parts a lay reader should recognise."""
    segs = []
    def add(label, sub, start=0):
        i = text.find(sub, start)
        if i >= 0:
            segs.append({"label": label, "s": i, "e": i + len(sub)})
            return i + len(sub)
        return start
    add("system", SYSTEM)
    m = re.search(r"<tools>.*?</tools>", text, re.S)
    if m:
        segs.append({"label": "tools", "s": m.start(), "e": m.end()})
    pos = 0
    for msg in messages[1:]:
        if msg["role"] == "user":
            pos = add("user", msg["content"], pos)
        elif msg["role"] == "assistant":
            if msg.get("content"):
                pos = add("assistant", msg["content"], pos)
            for tc in msg.get("tool_calls", []):
                i = text.find("<tool_call>", pos)
                j = text.find("</tool_call>", i) + len("</tool_call>")
                segs.append({"label": "tool_call", "s": i, "e": j}); pos = j
        elif msg["role"] == "tool":
            pos = add("tool_result", msg["content"], pos)
    return sorted(segs, key=lambda x: x["s"])


@torch.no_grad()
def generate(prompt_text, featured=(), sample_temp=None, max_new=MAX_NEW):
    ids = tok(prompt_text, return_tensors="pt", add_special_tokens=False)["input_ids"]
    out = model(ids, use_cache=True)
    past, logits = out.past_key_values, out.logits[0, -1]
    steps, t0 = [], time.time()
    for step in range(max_new):
        logp = torch.log_softmax(logits.float(), -1)
        k = TOPK_FEATURED if step in featured else TOPK
        top = torch.topk(logp, k)
        if sample_temp:
            probs = torch.softmax(logits.float() / sample_temp, -1)
            nxt = int(torch.multinomial(probs, 1))
        else:
            nxt = int(top.indices[0])
        cands = [{"t": tok.decode([int(i)]), "lp": round(float(l), 4)} for l, i in zip(top.values, top.indices)]
        steps.append({"t": tok.decode([nxt]), "id": nxt, "lp": round(float(logp[nxt]), 4), "c": cands})
        if nxt in END_IDS:
            break
        out = model(torch.tensor([[nxt]]), past_key_values=past, use_cache=True)
        past, logits = out.past_key_values, out.logits[0, -1]
    text = tok.decode([s["id"] for s in steps if s["id"] not in END_IDS])
    print(f"  generated {len(steps)} tokens in {time.time()-t0:.1f}s: {text!r}", file=sys.stderr)
    return text, steps


def parse_tool_call(text):
    m = re.search(r"<tool_call>\s*(\{.*\})\s*</tool_call>", text, re.S)
    return json.loads(m.group(1)) if m else None


def model_call(messages, label, featured=()):
    prompt = render(messages)
    text, steps = generate(prompt, featured=featured)
    return {
        "label": label,
        "prompt": prompt,
        "prompt_tokens": pieces(prompt),
        "segments": segments(prompt, messages),
        "output": text,
        "steps": steps,
    }


def run_turn(messages, calls, turn_label, featured=()):
    """Harness loop: call model; if it asks for a tool, run it and call again."""
    for _ in range(3):
        call = model_call(messages, f"{turn_label} · call {len([c for c in calls if c['label'].startswith(turn_label)]) + 1}", featured)
        calls.append(call)
        tc = parse_tool_call(call["output"])
        if not tc:
            messages.append({"role": "assistant", "content": call["output"].strip()})
            return
        call["tool_call"] = tc
        city = tc.get("arguments", {}).get("city", "").lower()
        result = WEATHER.get(city, {"error": "city not found"})
        call["tool_result"] = result
        messages.append({"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": tc}]})
        messages.append({"role": "tool", "name": tc["name"], "content": json.dumps(result)})
        featured = ()


messages = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": "Will it rain in Accra tomorrow? Should I carry an umbrella?"}]
calls = []
print("turn 1", file=sys.stderr)
run_turn(messages, calls, "Turn 1", featured=(0, 1, 2, 3, 4, 5))
messages.append({"role": "user", "content": "What about Kumasi?"})
print("turn 2", file=sys.stderr)
run_turn(messages, calls, "Turn 2")

# Sampling demo: same final-answer prompt, sampled at different temperatures.
final_prompt = calls[1]["prompt"] if len(calls) > 1 else calls[0]["prompt"]
samples = {}
for temp in (0.3, 1.0, 1.8):
    samples[str(temp)] = []
    for seed in range(3):
        torch.manual_seed(seed + 1)
        text, _ = generate(final_prompt, sample_temp=temp, max_new=45)
        samples[str(temp)].append(text)

# Tokenizer comparison. PLACEHOLDER Twi pair: replace with a sentence checked by a Twi speaker.
pairs = [
    {"lang": "English", "text": "How are you? My name is Kofi. Thank you."},
    {"lang": "Twi", "text": "Wo ho te sɛn? Me din de Kofi. Medaase."},
]
toks = {"Qwen2.5 (open model used here)": tok}
for name, repo in [("GPT-2 (2019)", "openai-community/gpt2")]:
    toks[name] = AutoTokenizer.from_pretrained(repo)
compare = []
for name, t in toks.items():
    row = {"tokenizer": name, "results": []}
    for p in pairs:
        ids = t(p["text"], add_special_tokens=False)["input_ids"]
        row["results"].append({"lang": p["lang"], "pieces": [t.decode([i]) for i in ids]})
    compare.append(row)
try:
    import tiktoken
    enc = tiktoken.get_encoding("o200k_base")
    row = {"tokenizer": "GPT-4o family (o200k)", "results": []}
    for p in pairs:
        ids = enc.encode(p["text"])
        row["results"].append({"lang": p["lang"], "pieces": [enc.decode([i]) for i in ids]})
    compare.append(row)
except Exception as e:  # network may block the tiktoken download
    print("tiktoken skipped:", e, file=sys.stderr)

json.dump({
    "model": MODEL,
    "context_window": model.config.max_position_embeddings,
    "system": SYSTEM,
    "tools": TOOLS,
    "messages": messages,
    "calls": calls,
    "samples": samples,
    "tokenizer_compare": {"pairs": pairs, "rows": compare, "placeholder": True},
}, open("data/run.json", "w"), ensure_ascii=False)
print("wrote data/run.json", file=sys.stderr)
