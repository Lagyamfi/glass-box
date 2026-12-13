# Glass Box

An interactive explainer of what actually happens when you chat with an AI assistant such as Claude or ChatGPT.
It follows one real conversation ("Will it rain in Accra tomorrow? Should I carry an umbrella?") through
10 scenes: the hidden document sent to the model, tokens, next-token probabilities, the generation loop,
tool calls, resending the conversation, and the context window.

Two views: **Simple** for non-technical audiences and **Under the hood** for raw prompts and API payloads.

## Layout

- `site/index.html` — the page (vanilla JS, no build step)
- `site/glassbox.json` — compact data the page loads
- `data/generate.py` — runs a small open model (Qwen2.5-1.5B-Instruct) through the conversation, including
  real tool calls, and records tokens, top-k probabilities and samples into `data/run.json`
- `data/prep.py` — compacts `data/run.json` into `site/glassbox.json`
- `docs/PLAN.md` — the original plan

## Run it

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install transformers tiktoken accelerate
python data/generate.py   # about 3 minutes on CPU
python data/prep.py
cd site && python3 -m http.server 8000   # open http://localhost:8000
```

## Honesty notes

Tokens, probabilities and replies come from a real run of a small open model. The weather results are mocked,
the system prompt was written for the demo, and the Twi sentence is a placeholder awaiting review by a Twi speaker.
