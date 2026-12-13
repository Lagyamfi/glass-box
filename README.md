# Glass Box

An interactive explainer of what actually happens when you chat with an AI assistant such as Claude or
ChatGPT: the hidden document the app sends, tokens, next-token probabilities, the tool loop, resending the
conversation, and the context window. It follows one real recorded conversation
("Will it rain in Accra tomorrow? Should I carry an umbrella?").

Two views: **Simple** for non-technical audiences and **Under the hood** for raw prompts and API payloads.

## How it fits together

```
pipeline/   Python: records traces by running a real open model through a harness loop
schema/     trace.schema.json, generated from pipeline/glassbox/trace.py
traces/     recorded traces the site shows (+ extras such as tokenizer comparisons)
web/        the site: Vite + React + TypeScript, reads traces only
docs/       plans and spike reports
legacy/v1/  the first single-page prototype
```

Everything the site shows comes from a **trace** (`glassbox-trace/0.1`): a record of the conversation, each
model call's exact input tokens (labelled by part: system prompt, tool menu, user turn, ...), every generated
token with the model's top alternatives, tool calls and results. Traces carry a fidelity level (0 harness only,
1 with probabilities, 2 with model internals) so imported logs from closed models can be shown honestly.

## Develop

```bash
# site
cd web && npm install && npm run dev        # http://localhost:5173

# tests
cd web && npm test && npm run build && npx playwright test
cd pipeline && pip install -e ".[dev]" && pytest
```

## Record a trace

```bash
cd pipeline
pip install -e ".[ml,dev]"   # CPU torch: pip install --index-url https://download.pytorch.org/whl/cpu torch
python -m glassbox.record scenarios/accra-umbrella.json --model Qwen/Qwen2.5-1.5B-Instruct --out ../traces/accra-umbrella.json
python -m glassbox.extras.tokenizers --out ../traces/extras/tokenizer-compare.json
```

Model-specific details (chat template, tool-call format, document segmentation) live in
`pipeline/glassbox/adapters/`. To use another model family, add an adapter.

If you change `pipeline/glassbox/trace.py`, regenerate the schema and types:

```bash
cd pipeline && python -m glassbox.schema > ../schema/trace.schema.json
cd ../web && npm run types
```

## Honesty notes

Tokens, probabilities and replies come from a real run of a small open model. The weather results are mocked,
the system prompt was written for the demo, and the Twi sentence is a placeholder awaiting review by a Twi speaker.
See `docs/spikes/model-choice.md` for why this model, and `docs/PLAN-v2.md` for where this is going.
