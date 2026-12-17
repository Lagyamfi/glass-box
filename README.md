# Glass Box

A workbench for understanding what happens inside LLM apps and agents: the hidden document the app builds,
tokens, next-token probabilities, the tool loop, MCP, memory, the context budget and compaction, and what
the model computes inside. Everything shown comes from real recorded runs of an open model
(IBM Granite 4.0 1B), never from illustrations.

Live: https://lagyamfi.github.io/glass-box/

| Page | What it is |
|------|------------|
| **Home** (`/`) | Three ways in, the recorded runs by topic with what to notice in each, and how to make and open your own run. |
| **Story** (`/?view=story`) | One conversation ("Will it rain in Accra tomorrow?") in four chapters, from the chat window down to the layers, with links into the real runs. Plain and Technical levels. |
| **A run** (`/?view=run&trace=<file>`) | Any recorded run: how the app was set up (with links to the code), what to notice, the run next to its "what if" variants, and every step. A model call shows what changed in its document message by message, what it wrote, and what happened inside the model. |
| **Forward pass** (`/forward-pass/`) | Granite running in the browser, drawn block by block; it re-runs as you type and shows how long each pass took (a fork of Transformer Explainer, see `forward-pass/`). |

The design, and why it is shaped this way, is in [`docs/DESIGN.md`](docs/DESIGN.md).

## How it fits together

```
pipeline/      Python: the harness (agent loop), recorder, model internals, exports
  glassbox/harness/   the app around the model: tool sources (Python, mock, MCP), context policy, memory
  glassbox/servers/   demo tools, also runnable as MCP servers (python -m glassbox.servers.weather)
  scenarios/          what to record: the app's prompt, tools, budget, memory, and the user's messages
schema/        trace.schema.json and internals.schema.json, generated from pipeline/glassbox/trace.py
traces/        recorded runs the site shows (traces/compare: other models, not loaded by the site)
web/           the site: Vite + React + TypeScript, reads traces only
forward-pass/  the forward-pass view (SvelteKit fork of Transformer Explainer; see its GLASSBOX_CHANGES.md)
deploy/        hosting shells for the engine (Hugging Face Space, cluster)
docs/          plans and spike reports
```

A **trace** (`glassbox-trace/0.2`) records a run: every event the app went through (session start, tool
discovery with MCP messages, memory reads and writes, user messages, model calls, tool calls and results,
context truncation or compaction) and, for each model call, the exact input tokens labelled by part (system
prompt, tool menu, user turn, ...) and every generated token with the model's top alternatives. Fidelity:
0 app events only, 1 with probabilities, 2 with model internals (an attached sidecar: logit lens, attention,
leave-one-out tests).

## The harness

`glassbox.harness` is a small but complete agent loop, written to be read:

- **Tools** come from sources that *discover* them and *run* them: Python functions, recorded mock results,
  or MCP servers over stdio (the official MCP Python SDK; the trace keeps every JSON-RPC message).
- **Context**: a token budget with a policy. `truncate` drops the oldest whole exchanges (a tool call never
  loses its result); `compact` asks the model to summarise them, and that summarising call is recorded too.
- **Memory**: a `remember` tool; saved notes are pasted into the system prompt of later sessions.

Scenario files configure all of this; see the docstring of `pipeline/glassbox/record.py`.

## Develop

```bash
cd web && npm install && npm run dev                 # http://localhost:5173
cd web && npm test && npm run build && npx playwright test
cd pipeline && pip install -e ".[dev]" && pytest     # no model needed: a scripted model stands in
cd forward-pass && npm ci --legacy-peer-deps && npm run test:unit && npm run test:e2e   # e2e needs pipeline[local]
```

## Run the model on your own machine

In a browser on a processor, one pass of the forward-pass view takes seconds. The same model outside the
browser takes a fraction of a second, so the view can follow your typing:

```bash
cd pipeline
pip install -e ".[local]"            # onnxruntime and a small web server; no torch
python -m glassbox.serve.local       # first start downloads the model (about 1.2 GB), then prints a link
```

Open the link it prints (the forward-pass page with `?engine=local`). The page then sends the token ids of
what you type to that server and draws what comes back; `?engine=browser` switches back. The server listens
on 127.0.0.1 only and answers only the Glass Box site and pages on your machine. Chrome asks once whether
the site may connect to devices on your machine: that is this server.

## Record

```bash
cd pipeline
pip install -e ".[ml,dev]"   # CPU torch: pip install --index-url https://download.pytorch.org/whl/cpu torch
python -m glassbox.record scenarios/accra-umbrella.json --out ../traces/accra-umbrella.json
python -m glassbox.record scenarios/accra-umbrella.json --variant rain-90 --out ../traces/accra-umbrella--rain-90.json
python -m glassbox.internals ../traces/accra-umbrella.json --focus m2@14   # logit lens, attention, leave-one-out
python -m glassbox.index ../traces
```

The default model is `ibm-granite/granite-4.0-1b` (`--model` to change it). Model-specific details (chat
template, tool-call format, document segmentation) live in `pipeline/glassbox/adapters/`.

If you change `pipeline/glassbox/trace.py`, regenerate the schema and types:

```bash
cd pipeline && python -m glassbox.schema > ../schema/trace.schema.json
cd ../web && npm run types
```

## Honesty notes

Tokens, probabilities, replies and internals come from real runs of a small open model. Each trace's notes say
what was staged: mocked weather results are labelled as mocked, system prompts were written for the demos, and
the MCP scenario uses live Open-Meteo data from its recording day. The browser views run the same model with
4-bit weights, so their numbers differ slightly from the full-precision recordings. The Twi sentence is a
placeholder awaiting review by a Twi speaker. See `docs/` for the plans and model-choice reports.
