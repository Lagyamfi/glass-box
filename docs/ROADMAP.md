# Glass Box roadmap

**Focus (Dec 2026):** a workbench for understanding LLMs and agents, first for our own learning. Public polish
comes later. Keep each topic simple to show but technically accurate: every number comes from a real run, and
anything staged (mocked results, invented prompts) is labelled in the trace.

## Topics and where they live

| Topic | Status | Harness part | Trace events | Scenario |
|-------|--------|--------------|--------------|----------|
| Tokens, next-token probabilities, sampling | done | model (`harness/model.py`) | `model_call` steps and samples | accra-umbrella |
| Inside the model (logit lens, attention, leave-one-out) | done | `internals.py` | internals sidecar | accra-umbrella |
| Forward pass, block by block | done | `forward-pass/` (browser) | — | five examples |
| Tool calls and the tool loop | done | `harness/loop.py`, `harness/tools.py` | `tool_call`, `tool_result` | accra-umbrella |
| MCP (stdio, tools) | done | `harness/mcp.py`, `servers/` | `tool_discovery` with JSON-RPC, `tool_result.messages` | mcp-weather |
| Memory across sessions | done | `harness/memory.py` | `session_start`, `memory_read`, `memory_write` | memory-kumasi |
| Context budget: truncation and compaction | done | `harness/context.py` | `context_event`, `model_call.purpose = compaction` | trip-compaction (+ truncate) |
| MCP resources and prompts | next | `harness/mcp.py` | new discovery kinds | — |
| Parallel tool calls, tool errors and retries | next | `harness/loop.py` | existing events | — |
| Prompt caching (what is reused between calls) | later | model | per-call cached-prefix length | — |
| Retrieval (RAG) as a tool | later | a server in `servers/` | existing events | — |
| Sub-agents (an agent as a tool) | later | nested harness | child trace link | — |
| Imported real agent sessions (Claude Code, API logs) | later | importers | fidelity 0 traces | — |

## Adding a topic

1. Add the behaviour to `pipeline/glassbox/harness/` as a swappable part; keep it small enough to read.
2. Record what it does as trace events (`pipeline/glassbox/trace.py`); keep the format additive and bump the
   minor version. Regenerate `schema/` and `web/src/trace/*.gen.ts`.
3. Test it with the scripted model in `pipeline/tests/test_harness.py` (no torch needed).
4. Write a scenario in `pipeline/scenarios/` with a `topic` and the `notice` lines (what the run shows, each
   pointing at an event), and record it with Granite. A test checks the lines against the recording.
5. Teach the run page the new events: a plain-words description in `web/src/explorer/events.ts`, the function
   that produces them in `web/src/explorer/code.ts` (a test checks the function exists), and the topic's
   label and colour in `web/src/topics.ts`. The home page, timeline, diff and compare need no change.

## Known limits

- One small open model (Granite 4.0 1B). Bigger models behave better; the machinery is the same.
- The forward-pass view cannot show a whole recorded model call: it takes about a dozen words of plain text.
- The forward-pass view re-runs as you type only where a pass takes under 1.2 s. In a browser on a CPU a pass
  takes 5 to 7 s (measured), so there it runs on Enter; on a graphics chip (WebGPU) it has not been measured.
  With the local engine (`python -m glassbox.serve.local`, page opened with `?engine=local`) it took 0.6 s.
- The local engine serves the forward pass only. Recording a run, the agent loop and the "inside the model"
  analysis still run from the command line; the web pages do not call an engine for them yet.
- The hosted engine (Hugging Face ZeroGPU Space) is parked; recording runs locally on CPU.
