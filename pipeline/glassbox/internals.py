"""Compute model internals for a recorded trace (fidelity 2) and write them as a sidecar file.

    python -m glassbox.internals ../traces/accra-umbrella.json \
        --focus m2@0 --focus m2@don --focus m4@might

Every model call is replayed with the recorded tokens in one forward pass (teacher forcing), so the
internals describe exactly the run in the trace. Per generated token we keep:
  * the logit lens: the top guesses read out after every layer,
  * attention: the positions each layer looked at most (mean over heads).
For each --focus step we also run leave-one-out: delete each word of the input in turn and measure
how the probability of the chosen token changes.

Focus syntax: CALL@INDEX (step number) or CALL@TEXT (first step whose token, stripped, equals TEXT).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

from .trace import (Ablation, Attachment, CallInternals, Internals, ModelCall, StepInternals, Trace,
                    WordEffect)

LENS_K = 3
ATTN_K = 5
ATTN_MEAN_K = 12
NOTES = [
    "Logit lens: the model's final normalisation and output layer are applied to each intermediate layer. "
    "It approximates what the model would say if it stopped at that depth; early layers are often unreadable.",
    "Attention: averaged over all heads of a layer. Position 0 is left out because models park spare attention on "
    "the first token (an 'attention sink'). Attention shows where information can flow, not proof of why.",
    "Leave-one-out: each word of the document is removed in turn and the chosen token's probability is measured "
    "again. Large drops mean the word mattered for that choice.",
]


def words(tokens) -> list[tuple[int, int]]:
    """Group input token positions into words: a new word starts at whitespace or when the segment changes."""
    spans: list[tuple[int, int]] = []
    start = None
    for i, t in enumerate(tokens):
        if t.segment == "frame":
            if start is not None:
                spans.append((start, i))
                start = None
            continue
        boundary = (start is None or t.text[:1].isspace() or t.segment != tokens[start].segment
                    or tokens[i - 1].text.endswith(("\n", " ")))
        if boundary:
            if start is not None:
                spans.append((start, i))
            start = i
    if start is not None:
        spans.append((start, len(tokens)))
    return [(a, b) for a, b in spans if "".join(tokens[k].text for k in range(a, b)).strip()]


def find_step(call: ModelCall, spec: str) -> int:
    if spec.isdigit():
        return int(spec)
    for i, s in enumerate(call.output.steps or []):
        if s.token.text.strip() == spec:
            return i
    raise SystemExit(f"{call.id}: no step whose token is {spec!r}")


class Lens:
    def __init__(self, model_id: str, dtype: str = "fp32", loaded=None):
        from .model import load

        lm = loaded or load(model_id, dtype, eager_attention=True)
        self.torch = lm.torch
        self.tok = lm.tok
        self.model = lm.model
        inner = self.model.model
        self.norm = inner.norm
        self.head = self.model.get_output_embeddings()
        # Some models scale their output scores after the output layer (Granite divides by 8); the lens must
        # do the same, or every layer looks far more confident than the model really is.
        self.logits_scale = float(getattr(self.model.config, "logits_scaling", 1.0) or 1.0)

    def call_internals(self, call: ModelCall) -> CallInternals:
        torch = self.torch
        ids_in = [t.id for t in call.input.tokens]
        gen = [s.token.id for s in call.output.steps]
        n_in = len(ids_in)
        seq = torch.tensor([ids_in + gen[:-1]], device=self.model.device)
        with torch.no_grad():
            out = self.model(seq, output_hidden_states=True, output_attentions=True)
        positions = torch.arange(n_in - 1, n_in - 1 + len(gen), device=self.model.device)
        hs = out.hidden_states  # L+1 tensors [1, seq, d]
        L = len(hs) - 1
        lens_by_layer = []
        with torch.no_grad():
            for layer, h in enumerate(hs):
                x = h[0, positions]
                x = x if layer == L else self.norm(x)  # the last hidden state already has the final norm
                logp = torch.log_softmax(self.head(x).float() / self.logits_scale, -1)
                top = torch.topk(logp, LENS_K)
                lens_by_layer.append([[(self.tok.decode([int(i)]), round(float(v), 3)) for v, i in zip(tv, ti)]
                                      for tv, ti in zip(top.values, top.indices)])
        steps = []
        for k, p in enumerate(positions.tolist()):
            per_layer = []
            stack = []
            for a in out.attentions:  # [1, heads, seq, seq]
                w = a[0, :, p, : p + 1].float().mean(0).clone()
                w[0] = 0.0
                stack.append(w)
                tv, ti = torch.topk(w, min(ATTN_K, w.numel()))
                per_layer.append([(int(i), round(float(v), 3)) for v, i in zip(tv, ti)])
            mean = torch.stack(stack).mean(0)
            tv, ti = torch.topk(mean, min(ATTN_MEAN_K, mean.numel()))
            steps.append(StepInternals(
                lens=[lens_by_layer[layer][k] for layer in range(L + 1)],
                attention=per_layer,
                attention_mean=[(int(i), round(float(v), 4)) for v, i in zip(tv, ti)],
            ))
        return CallInternals(model_call_id=call.id, input_length=n_in, steps=steps)

    def logprob(self, ids: list[int], target: int) -> float:
        torch = self.torch
        with torch.no_grad():
            logits = self.model(torch.tensor([ids], device=self.model.device)).logits[0, -1]
        return float(torch.log_softmax(logits.float(), -1)[target])

    def ablation(self, call: ModelCall, step: int) -> Ablation:
        toks = call.input.tokens
        ids_in = [t.id for t in toks]
        gen = [s.token.id for s in call.output.steps]
        prefix, target = gen[:step], gen[step]
        base = self.logprob(ids_in + prefix, target)
        effects = []
        t0 = time.time()
        spans = words(toks)
        for n, (a, b) in enumerate(spans):
            lp = self.logprob(ids_in[:a] + ids_in[b:] + prefix, target)
            effects.append(WordEffect(start=a, end=b, text="".join(toks[k].text for k in range(a, b)),
                                      segment=toks[a].segment, logprob=round(lp, 4)))
            if n % 50 == 0:
                print(f"    {call.id}@{step}: {n}/{len(spans)} words ({time.time() - t0:.0f}s)", file=sys.stderr)
        return Ablation(model_call_id=call.id, step=step, target=self.tok.decode([target]), logprob=round(base, 4),
                        effects=effects)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("trace", type=pathlib.Path)
    ap.add_argument("--focus", action="append", default=[], help="CALL@INDEX or CALL@TEXT, e.g. m2@don")
    ap.add_argument("--out", type=pathlib.Path, help="default: <trace>.internals.json next to the trace")
    ap.add_argument("--dtype", default="fp32", choices=["fp32", "bf16"])
    a = ap.parse_args(argv)
    trace = Trace.model_validate_json(a.trace.read_text())
    out = a.out or a.trace.with_name(a.trace.stem + ".internals.json")
    lens = Lens(trace.model.id, a.dtype)

    partial = out.with_name(out.name + ".partial")
    internals = compute(lens, trace, a.focus, checkpoint=partial)
    write(internals, trace, a.trace, out)
    partial.unlink(missing_ok=True)


class Checkpoint:
    """Saves finished pieces so a long run can resume after the machine restarts."""

    def __init__(self, path: pathlib.Path | None):
        self.path = path
        self.data = json.loads(path.read_text()) if path and path.exists() else {"calls": {}, "ablations": {}}
        if self.data["calls"] or self.data["ablations"]:
            print(f"  resuming: {len(self.data['calls'])} calls and {len(self.data['ablations'])} tests already done",
                  file=sys.stderr)

    def get(self, kind: str, key: str, model):
        raw = self.data[kind].get(key)
        return model.model_validate(raw) if raw else None

    def put(self, kind: str, key: str, value) -> None:
        self.data[kind][key] = value.model_dump(by_alias=True)
        if self.path:
            self.path.write_text(json.dumps(self.data))


MAX_FINAL_GAP = 0.02
"""Largest allowed difference between the lens's last layer and the recording, as a probability."""


def check_final_layer(ci: CallInternals, call: ModelCall) -> tuple[int, float]:
    """The lens's last layer is the model's real output, so it must match the recording: the same top token
    with (nearly) the same probability. Returns (steps whose top token matches, largest probability gap)."""
    import math

    agree, worst = 0, 0.0
    for s, st in zip(ci.steps, call.output.steps):
        text, lp = s.lens[-1][0]
        agree += text == st.token.text
        if st.logprob is not None:
            worst = max(worst, abs(math.exp(lp) - math.exp(st.logprob)))
    return agree, worst


def compute(lens: "Lens", trace: Trace, focus: list[str], checkpoint: pathlib.Path | None = None) -> Internals:
    """Logit lens and attention for every model call, plus leave-one-out for each focus step."""
    calls = {e.id: e for e in trace.events if e.type == "model_call"}
    ck = Checkpoint(checkpoint)
    results = []
    for c in calls.values():
        done = ck.get("calls", c.id, CallInternals)
        if done:
            results.append(done)
            continue
        t0 = time.time()
        ci = lens.call_internals(c)
        agree, worst = check_final_layer(ci, c)
        print(f"  {c.id}: {len(ci.steps)} steps, final layer agrees with the recording on {agree}/{len(ci.steps)}, "
              f"largest probability gap {worst:.4f} ({time.time() - t0:.0f}s)", file=sys.stderr)
        if agree < len(ci.steps) or worst > MAX_FINAL_GAP:
            raise SystemExit(f"{c.id}: the lens's last layer does not reproduce the recorded output; not saving")
        results.append(ci)
        ck.put("calls", c.id, ci)

    ablations = []
    for spec in focus:
        done = ck.get("ablations", spec, Ablation)
        if not done:
            cid, _, what = spec.partition("@")
            call = calls[cid]
            done = lens.ablation(call, find_step(call, what))
            ck.put("ablations", spec, done)
        ablations.append(done)

    return Internals(trace_id=trace.id, model_id=trace.model.id, lens_top_k=LENS_K, attention_top_k=ATTN_K,
                     notes=NOTES, calls=results, ablations=ablations)


def write(internals: Internals, trace: Trace, trace_path: pathlib.Path, out: pathlib.Path) -> None:
    """Save the sidecar and link it from the trace (which becomes fidelity 2)."""
    a_trace = trace_path
    out.write_text(internals.model_dump_json(by_alias=True))
    rel = out.name
    trace.attachments = [x for x in trace.attachments if x.kind != "internals"] + [
        Attachment(kind="internals", path=rel, description="Logit lens, attention and leave-one-out for this run")]
    trace.fidelity = 2
    a_trace.write_text(trace.model_dump_json(by_alias=True, exclude_none=True))
    print(f"wrote {out} ({out.stat().st_size // 1024} KB) and linked it from {a_trace.name}", file=sys.stderr)


if __name__ == "__main__":
    main()
