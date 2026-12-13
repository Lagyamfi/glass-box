# Glass Box — plan for the prototype

## Goal
One interactive page that walks through a single real-feeling conversation with an AI assistant
and shows, step by step, what actually happens behind the chat box. Two audiences:
- **You** (understanding the internals): an "Under the hood" toggle shows the raw API payloads.
- **Non-technical people**: the default "Simple" view uses plain words, analogies and animation.

## Core idea to get across
> The model only ever does one thing: read a long document and guess the next word-piece.
> Everything else (memory, tools, "searching the web", personality) is the **harness**
> building that document and acting on what the model writes.

## The story (one scenario, followed end to end)
User asks: *"Will it rain in Accra tomorrow? Should I carry an umbrella?"*
This needs a tool (weather lookup), so it shows the full agent loop without being technical.

## Scenes (step-through, keyboard + buttons)
| # | Scene | What it shows | Misconception it fixes |
|---|-------|---------------|------------------------|
| 0 | The chat you see | Normal chat UI | — |
| 1 | What's really sent | Hidden system prompt + tool list + your message, assembled into one document | "It's just my message" |
| 2 | Tokens | The document chopped into tokens (real tokenizer), counted; English vs Twi comparison | "It reads words like we do" |
| 3 | The guess | Real next-token probabilities (bar chart) from a small open model; temperature slider | "It looks the answer up" |
| 4 | The loop | Pick token, append, repeat; reply builds piece by piece | "It thinks of the whole answer at once" |
| 5 | Tool call | The model writes a structured request; the harness pauses it, runs the weather lookup, pastes the result in | "The model browses the web itself" |
| 6 | Final answer | Model continues with the tool result in its document | — |
| 7 | Second turn | "What about Kumasi?" → the *entire* conversation is resent; model has no memory between calls | "It remembers me" |
| 8 | Context window | A bar fills up; what happens when it's full (oldest content dropped/summarised) | "It can hold anything" |
| 9 | Recap | One diagram of the whole loop + links to model-internals visualisers | — |

Asides (small "Did you know?" cards): weights are frozen during a chat (it isn't learning from you);
nothing checks facts unless a tool is used (why hallucinations happen); every token costs time and money.

## Honesty rules
- Token probabilities come from a **small open model run for real** (precomputed), clearly labelled as
  "a small open model, not Claude/ChatGPT; big models work the same way at larger scale".
- Tokenization is real (actual tokenizer output).
- The system prompt and API payload follow the **real Messages API format**, but the content is a
  representative example; labelled as such.
- The weather result is a mocked tool response, labelled.

## Tech
- Single self-contained HTML page (vanilla JS, inline SVG/CSS, no build step), published as a
  private Artifact. Works on phone and laptop, light/dark, presenter-friendly (arrow keys, big text).
- Data generated offline by a Python script (torch CPU + transformers, small instruct model such as
  Qwen2.5-0.5B-Instruct) and embedded as JSON.

## Out of scope for v1
- Live model in the browser, free-form chat, attention/layer internals (link to Transformer Explainer
  and bbycroft.net/llm instead), multiple scenarios, translations of the UI.

## Milestones
1. Data script: tokenizations + next-token distributions for the scripted reply.
2. Page skeleton: scene engine, Simple/Under-the-hood toggle, navigation.
3. Scenes 0–4 (document, tokens, probabilities, loop).
4. Scenes 5–9 (tool loop, second turn, context window, recap).
5. Polish pass: mobile check, screenshots, wording review for non-tech readers.

## Open questions
- Presenter-led vs self-serve (affects how much text is on screen).
- A correct Twi sentence + English translation for the tokenization demo.
