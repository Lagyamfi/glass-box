"""Compact data/run.json into site/glassbox.json for the page."""
import json, math

d = json.load(open("data/run.json"))


def label_tokens(call):
    # The whole tool section the template adds ("# Tools" ... end of system turn) is the tool menu.
    text = call["prompt"]
    ts = text.find("# Tools")
    te = text.find("<|im_end|>", ts)
    segs = [s for s in call["segments"] if s["label"] != "tools"] + [{"label": "tools", "s": ts, "e": te}]
    out = []
    for p in call["prompt_tokens"]:
        lab = "frame"
        for s in segs:
            if s["s"] <= p["s"] < s["e"]:
                lab = s["label"]; break
        out.append([p["t"], p["id"], lab])
    return out


def steps(call):
    return [[s["t"], round(math.exp(s["lp"]), 4), [[c["t"], round(math.exp(c["lp"]), 5)] for c in s["c"]]]
            for s in call["steps"]]


calls = []
for c in d["calls"]:
    calls.append({
        "label": c["label"],
        "prompt": c["prompt"],
        "tokens": label_tokens(c),
        "output": c["output"],
        "steps": steps(c),
        "tool_call": c.get("tool_call"),
        "tool_result": c.get("tool_result"),
    })

# The same conversation in the shape of Anthropic's Messages API (illustrative mapping).
api_tools = [{"name": t["function"]["name"], "description": t["function"]["description"],
              "input_schema": t["function"]["parameters"]} for t in d["tools"]]


def api_messages(upto_msgs):
    out, n = [], 0
    for m in upto_msgs[1:]:
        if m["role"] == "user":
            out.append({"role": "user", "content": m["content"]})
        elif m["role"] == "assistant" and m.get("tool_calls"):
            n += 1
            fn = m["tool_calls"][0]["function"]
            out.append({"role": "assistant", "content": [{"type": "tool_use", "id": f"toolu_0{n}", "name": fn["name"], "input": fn["arguments"]}]})
        elif m["role"] == "tool":
            out.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": f"toolu_0{n}", "content": m["content"]}]})
        elif m["role"] == "assistant":
            out.append({"role": "assistant", "content": m["content"]})
    return out

msgs = d["messages"]
# message prefixes that were sent on each of the four calls
prefix_lens = [2, 4, 6, 8]
api = [{"model": "any-chat-model", "max_tokens": 1024, "system": d["system"], "tools": api_tools,
        "messages": api_messages(msgs[:n])} for n in prefix_lens]

json.dump({
    "model": d["model"],
    "context_window": d["context_window"],
    "messages": msgs,
    "calls": calls,
    "api": api,
    "samples": d["samples"],
    "tokenizer_compare": d["tokenizer_compare"],
}, open("site/glassbox.json", "w"), ensure_ascii=True, separators=(",", ":"))
print(open("site/glassbox.json").read().__len__(), "bytes")
