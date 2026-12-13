# Glass Box v2 — plan

Status: draft for discussion (13 Dec 2026). v1 is the single-page prototype in `site/`.

## What v2 is

A public website that shows what happens when someone uses an AI assistant, from the chat window
down to the model's internals, and lets people try it on their own questions or their own real logs.

Decided so far:
- **Audience:** public website (non-technical visitors first, with depth for technical ones).
- **Platform:** deployed web app (TypeScript build, static hosting, optional live backend).
  The Claude artifact stays as a quick preview only.
- **Priorities:** (1) inside the model, (2) conversation tree, (3) live mode + importing real traces.
- **Later:** Twi/English fairness lens, long agent-session map, narration/presenter mode, UI translations.

## Principles

1. **Everything shown comes from a trace.** One open, versioned format is the single source of truth
   for recorded runs, live runs and imported logs. The UI never invents data.
2. **Fidelity is always labelled.** Different sources expose different depths; the UI shows what is
   real, what is estimated and what is not observable (for example Claude's internals).
3. **One continuous space, not slides.** The signature interaction is a semantic zoom:
   chat → document → token → layers → back, in one canvas.
4. **Plain words first, depth on demand.** Simple and Under-the-hood views remain.
5. **Careful with interpretability claims.** Attention is not an explanation and the logit lens is an
   approximation; wording gets reviewed, and counterfactual experiments are preferred where possible.

## 1. Trace format (the core abstraction)

`glassbox-trace` v0.1, JSON Schema in `schema/`, TypeScript types and Pydantic models generated from it.

- **run:** id, created, provenance (`recorded` | `live` | `imported`), source app, licence notes.
- **model:** name, parameter count, layers, heads, vocab size, context window, tokenizer id.
- **harness:** system prompt, tool definitions, chat template (if known), sampling settings.
- **events (ordered):** user message, model call, tool call, tool result, assistant message,
  context truncation or compaction, error.
- **model call:** input tokens (text, id, segment label), output steps, stop reason, timing.
- **step:** chosen token, probability, top-k alternatives; optional `internals` and `branches`.
- **internals (open models only):** logit lens per layer (top-k), attention summaries (per layer,
  top source tokens), attribution or ablation results for selected steps.
- **branches:** alternative token at a step → continuation (recorded or generated on demand).

Fidelity levels the UI understands:

| Level | Source examples | What is available |
|-------|-----------------|-------------------|
| 0 Harness | Claude Code transcripts, Anthropic API logs | messages, tools, tool calls; token counts estimated |
| 1 Probabilities | OpenAI logs with logprobs, our recorder | + per-token top-k probabilities |
| 2 Internals | our recorder or live server on an open model | + logit lens, attention, ablations, branches |

## 2. Inside the model (priority 1)

Tied to the existing story ("Should I carry an umbrella?").

- **Logit lens:** watch the next-token guess form layer by layer (for example a vague guess early on,
  a firm "No" near the end). Store the top 5 per layer for every generated token.
- **Where it looked:** for a chosen output token, the input tokens with the most attention or
  attribution, drawn as threads back into the document (expected: "5%" in the tool result).
- **Counterfactual edits:** change the forecast to 40% or 90% and see the probability of "No"
  and the whole answer change. This is the most honest form of "why" for lay people.
  Precomputed variants in recorded mode; any edit in live mode.
- **Model anatomy strip:** embedding → 28 layers → unembedding as one strip, with the current token's
  journey animated; a link out to Transformer Explainer and bbycroft for the arithmetic.
- **Stretch: interpretable features.** Use open sparse autoencoders or transcoders (for example
  Gemma Scope, or the models Anthropic's circuit-tracer supports) to show labelled concepts lighting up
  ("rain", "probability", "Accra"). Depends on the model-choice spike.

## 3. Conversation tree (priority 2)

- At every step, alternatives above a probability threshold become branches.
- Visual: a "river" where the chosen path is thickest and branch width equals probability;
  clicking a branch replays the conversation that would have followed.
- Showcase branches, precomputed: the 16% "answer without the tool" branch (expected to make up a
  forecast), the 14% "Yes" first word, and a high-temperature branch.
- Live mode generates branches on click (bounded depth and length).
- Shows the probability of the whole answer, not just each token.

## 4. Live mode + imported traces (priority 3)

**Live server** (needed for internals; browsers can't easily expose hidden states):
- Python, FastAPI, transformers with nnsight or TransformerLens hooks; streams trace events over SSE.
- Real tools: weather via Open-Meteo (free, no key), plus a calculator; tool loop run by the server.
- Hosting candidates: Hugging Face Spaces (ZeroGPU), Modal, or a small rented GPU. Decision depends on budget.
- Public-site safeguards: rate limits, max tokens, queue, no prompt storage by default, input moderation.

**In-browser fallback** (later): transformers.js + WebGPU with a small model for level 1 only.

**Imports, processed entirely in the browser (never uploaded):**
1. Anthropic Messages API request/response JSON.
2. Claude Code session transcripts (JSONL).
3. OpenAI Chat Completions logs (with logprobs → level 1).
Later: claude-trace output, OpenTelemetry GenAI spans, Langfuse exports.
Claude's tokenizer isn't public, so token counts for Claude traces are labelled as estimates.

A real showcase trace: record a genuine Claude Code session (you run claude-trace locally) so the
public site shows a real production harness alongside the small open model.

## 5. Front end

- TypeScript, Vite, React; D3 for scales and layouts; Canvas/WebGL (PixiJS or regl) for dense views
  such as attention and the token field; a small state store (Zustand).
- The scene engine becomes a camera over one zoomable space, driven by the trace.
- Performance budget: first view under 2 s on a mid-range phone; heavy internals load on demand.
- Accessibility: keyboard navigation, reduced motion, colour-blind-safe segment palette, text
  alternatives for every visual.

## 6. Repository and engineering

```
schema/      trace JSON Schema + generated TS/Python types
pipeline/    recorder, internals extraction, branch generation, exporters (Python, uv)
server/      live API (FastAPI)
web/         front end (Vite + React + TS)
traces/      showcase traces (compressed; large files as release assets)
docs/        plans, design notes, honesty notes
```

- Tests: pytest (pipeline, schema round-trips), Vitest (importers, reducers), Playwright
  (scene smoke tests and screenshots at phone and laptop widths).
- CI: GitHub Actions for lint, test and build; deploy previews per pull request; static deploy to
  GitHub Pages or Cloudflare Pages.
- Reproducibility: pinned model revisions and seeds recorded in every trace.

## 7. Phases

| Phase | Outcome | Depends on |
|-------|---------|------------|
| 0 Spikes | Model choice; size of internals data; live hosting cost; WebGPU check | — |
| 1 Foundation | Trace schema v0.1, recorder emits it, new web app reaches v1 parity, CI + deploy | 0 |
| 2 Inside the model | Logit lens, where-it-looked, counterfactual edits, semantic zoom | 1 |
| 3 Conversation tree | Precomputed showcase branches + river view | 1 (2 helps) |
| 4 Live mode | Server, real weather tool, free prompts, safeguards | 1, budget |
| 5 Imports | Anthropic JSON, Claude Code JSONL, OpenAI logs, fidelity UI | 1 |
| Later | Twi lens, agent-session map, presenter mode, translations | — |

Each phase ends with a short test of the site with three to five non-technical people.

### Phase 0 spikes in detail
- **Model choice:** we need reliable tool calling and open interpretability tooling in one small model.
  Candidates: Qwen2.5/Qwen3 small instruct models, Gemma 2/3 2B, Llama 3.2 1B/3B. Criteria: tool-call
  reliability on our scenario, SAE/transcoder availability, licence, CPU/GPU cost.
- **Data size:** logit lens + attention summaries for a 600-token run; target under 5 MB compressed.
- **Hosting:** cost per 1,000 live sessions on each candidate host.
- **Browser:** can a 0.5B model run with WebGPU on a typical phone fast enough to be worth it?

## Risks

- **Overclaiming interpretability.** Mitigate with careful wording, counterfactuals, and an expert review.
- **"Big model" gap.** Internals exist only for small open models; the site must say clearly that Claude's
  and ChatGPT's internals aren't observable, and why the mechanism is still the same.
- **Live cost and abuse.** Rate limits, queue, caps, a kill switch.
- **Privacy.** Imports stay in the browser; live prompts aren't stored by default.
- **Phone performance** for dense visuals: progressive loading and simpler phone layouts.
- **Licences** of models and traces shown publicly.

## Open decisions

1. Monthly budget for a live GPU backend (free tier only, or a small paid budget).
2. Make the repository public and open source, and under which licence.
3. Name and domain for the public site.
4. Any front-end framework preference (React assumed).
