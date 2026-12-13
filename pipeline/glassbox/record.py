"""Record a Glass Box trace by running a scenario through a real open model.

    python -m glassbox.record scenarios/accra-umbrella.json \
        --model Qwen/Qwen2.5-1.5B-Instruct --out ../traces/accra-umbrella.json

The harness loop is the same one every chat app runs: render the conversation into one document,
let the model write until it stops, run any tool it asked for, append the result, repeat.
Every generated token is recorded with the model's top alternatives.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
from datetime import datetime, timezone

from . import __version__
from .adapters import adapter_for, label_tokens
from .trace import (Alternative, AssistantMessage, Variant, Harness, ModelCall, ModelInfo, ModelInput, ModelOutput,
                    Provenance, Sample, Sampling, Step, Timing, Token, ToolCall, ToolDef, ToolResult, Trace,
                    UserMessage)

TOP_K = 12


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Recorder:
    def __init__(self, model_id: str, dtype: str = "fp32", max_new_tokens: int = 160):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.model_id = model_id
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=torch.bfloat16 if dtype == "bf16" else torch.float32)
        self.model.eval()
        self.adapter = adapter_for(model_id, self.tok)
        self.max_new = max_new_tokens
        self.end_ids = {i for i in [self.tok.eos_token_id, *[self.tok.convert_tokens_to_ids(s) for s in self.adapter.stop_strings]]
                        if isinstance(i, int) and i >= 0}

    # -- model info ---------------------------------------------------------------------------
    def model_info(self) -> ModelInfo:
        cfg = getattr(self.model.config, "text_config", self.model.config)
        return ModelInfo(
            id=self.model_id,
            revision=getattr(self.model.config, "_commit_hash", None),
            parameters=sum(p.numel() for p in self.model.parameters()),
            layers=cfg.num_hidden_layers,
            attention_heads=cfg.num_attention_heads,
            layer_types=lt if (lt := getattr(cfg, "layer_types", None)) and len(set(lt)) > 1 else None,  # only for hybrids
            vocab_size=len(self.tok),
            context_window=getattr(cfg, "max_position_embeddings", None),
            open_weights=True,
        )

    # -- one document → tokens with segment labels --------------------------------------------
    def tokens(self, text: str, messages: list[dict]) -> list[Token]:
        enc = self.tok(text, return_offsets_mapping=True, add_special_tokens=False)
        labels = label_tokens(enc["offset_mapping"], self.adapter.spans(text, messages))
        return [Token(id=i, text=text[a:b], segment=lab)
                for i, (a, b), lab in zip(enc["input_ids"], enc["offset_mapping"], labels)]

    # -- generation ---------------------------------------------------------------------------
    def generate(self, prompt: str, temperature: float | None = None, max_new: int | None = None):
        """Greedy (temperature None) or sampled generation, recording the top-k at every step."""
        torch = self.torch
        ids = self.tok(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"]
        steps, chosen = [], []
        with torch.no_grad():
            out = self.model(ids, use_cache=True)
            past, logits = out.past_key_values, out.logits[0, -1]
            hit_end = False
            for _ in range(max_new or self.max_new):
                logp = torch.log_softmax(logits.float(), -1)
                if temperature:
                    nxt = int(torch.multinomial(torch.softmax(logits.float() / temperature, -1), 1))
                else:
                    nxt = int(torch.argmax(logp))
                top = torch.topk(logp, TOP_K)
                steps.append(Step(
                    token=Token(id=nxt, text=self.tok.decode([nxt]), segment="assistant"),
                    logprob=round(float(logp[nxt]), 5),
                    top=[Alternative(text=self.tok.decode([int(i)]), id=int(i), logprob=round(float(v), 5))
                         for v, i in zip(top.values, top.indices)],
                ))
                if nxt in self.end_ids:
                    hit_end = True
                    break
                chosen.append(nxt)
                out = self.model(torch.tensor([[nxt]]), past_key_values=past, use_cache=True)
                past, logits = out.past_key_values, out.logits[0, -1]
        text = self.adapter.clean_output(self.tok.decode(chosen))
        return text, steps, hit_end

    # -- the harness loop ---------------------------------------------------------------------
    def run(self, scenario: dict) -> Trace:
        h = scenario["harness"]
        tools = [{"type": "function", "function": t} for t in h["tools"]]
        mocks = scenario.get("mock_tools", {})
        samples_cfg = scenario.get("samples")
        messages = [{"role": "system", "content": h["system_prompt"]}]
        events: list = []
        n = {"u": 0, "m": 0, "tc": 0, "tr": 0, "a": 0}

        def nid(kind: str) -> str:
            n[kind] += 1
            return f"{kind}{n[kind]}"

        for turn, user_text in enumerate(scenario["turns"], start=1):
            messages.append({"role": "user", "content": user_text})
            events.append(UserMessage(id=nid("u"), text=user_text))
            used_tool = False
            for _ in range(4):  # cap tool rounds per turn
                prompt = self.adapter.render(messages, tools)
                t0 = time.time()
                started = now_iso()
                text, steps, hit_end = self.generate(prompt)
                toks = self.tokens(prompt, messages)
                calls = self.adapter.parse_tool_calls(text)
                for s in steps:
                    s.token.segment = "tool_call" if calls else "assistant"
                mc = ModelCall(
                    id=nid("m"), turn=turn,
                    input=ModelInput(text=prompt, tokens=toks, token_count=len(toks)),
                    output=ModelOutput(text=text, steps=steps,
                                       stop_reason="tool_use" if calls else ("end_turn" if hit_end else "max_tokens")),
                    timing=Timing(started=started, duration_ms=round((time.time() - t0) * 1000)),
                )
                if samples_cfg and samples_cfg["turn"] == turn and used_tool == samples_cfg.get("after_tool", False) and not calls:
                    mc.samples = self.samples(prompt, samples_cfg)
                events.append(mc)
                print(f"  turn {turn} {mc.id}: {len(toks)} in, {len(steps)} out: {text[:70]!r}", file=sys.stderr)
                if not calls:
                    messages.append({"role": "assistant", "content": text})
                    events.append(AssistantMessage(id=nid("a"), model_call_id=mc.id, text=text))
                    break
                used_tool = True
                messages.append(self.adapter.tool_call_message(calls))
                for c in calls:
                    tc = ToolCall(id=nid("tc"), model_call_id=mc.id, name=c.name or "unknown", arguments=c.arguments, raw=c.raw)
                    events.append(tc)
                    mock = mocks.get(tc.name, {})
                    key = str(c.arguments.get(mock.get("key", ""), "")).strip().lower()
                    result = mock.get("results", {}).get(key, mock.get("default", {"error": "unknown tool"}))
                    events.append(ToolResult(id=nid("tr"), tool_call_id=tc.id, content=result, mocked=True))
                    messages.append(self.adapter.tool_result_message(tc.name, json.dumps(result)))

        return Trace(
            id=scenario["id"], title=scenario["title"], fidelity=1,
            variant=Variant(**scenario["variant"]) if scenario.get("variant") else None,
            provenance=Provenance(kind="recorded", source=f"glassbox-recorder {__version__}", created=now_iso(),
                                  notes=scenario.get("notes", [])),
            model=self.model_info(),
            harness=Harness(name=h["name"], system_prompt=h["system_prompt"],
                            tools=[ToolDef(**t) for t in h["tools"]],
                            sampling=Sampling(strategy="greedy", repetition_penalty=1.0),
                            chat_template=self.adapter.chat_template_name),
            events=events,
        )

    def samples(self, prompt: str, cfg: dict) -> list[Sample]:
        out = []
        for temp in cfg["temperatures"]:
            for seed in cfg["seeds"]:
                self.torch.manual_seed(seed)
                text, steps, hit_end = self.generate(prompt, temperature=temp, max_new=cfg["max_tokens"])
                out.append(Sample(temperature=temp, seed=seed, max_tokens=cfg["max_tokens"], text=text,
                                  truncated=not hit_end))
        return out


def apply_variant(scenario: dict, key: str) -> dict:
    """A copy of the scenario with one variant's tool results swapped in (and its turns, if limited)."""
    v = next((v for v in scenario.get("variants", []) if v["key"] == key), None)
    if v is None:
        raise SystemExit(f"no variant {key!r} in scenario {scenario['id']}")
    out = json.loads(json.dumps(scenario))
    for tool, results in v.get("mock_overrides", {}).items():
        out["mock_tools"][tool]["results"].update(results)
    if v.get("turns"):
        out["turns"] = out["turns"][: v["turns"]]
    out.pop("samples", None)
    out.pop("variants", None)
    out["id"] = f"{scenario['id']}--{key}"
    out["variant"] = {"of": scenario["id"], "change": v["change"], "key": key}
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("scenario", type=pathlib.Path)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--dtype", default="fp32", choices=["fp32", "bf16"])
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--variant", help="record a what-if variant declared in the scenario, by key")
    a = ap.parse_args(argv)
    scenario = json.loads(a.scenario.read_text())
    if a.variant:
        scenario = apply_variant(scenario, a.variant)
    trace = Recorder(a.model, a.dtype).run(scenario)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(trace.model_dump_json(by_alias=True, exclude_none=True))
    print(f"wrote {a.out} ({a.out.stat().st_size // 1024} KB)", file=sys.stderr)


if __name__ == "__main__":
    main()
