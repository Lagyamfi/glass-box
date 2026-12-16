# Glass Box site design (final, 16 Dec 2026)

Sketches: https://claude.ai/artifact/FnEEQzLZVsNXUsAHRJzX8N (five artboards: home, a run, the document
diff, inside a model call, the story). This file is the written spec those sketches stand for.

## Who it is for

First, an AI engineer or data scientist learning how LLM apps and agents work (us). A plain-words audience
comes later; the story keeps a Plain level for them. Phone layouts must work but are not designed.

## The idea

**A recorded run is the central object, and every tool is a view of a run.** The story is one guided run; the
run pages show any run step by step; the forward pass shows the model's arithmetic. One top bar joins them.

## Pages and addresses

| Page | Address | Notes |
|------|---------|-------|
| Home | `/` | Three ways in, the runs by topic, "make your own run". |
| Story | `/?view=story#<step>` | Old links `/#<step>` keep working. |
| Run | `/?view=run&trace=<file>&event=<id>&tab=<tab>` | Old `?view=explore` links keep working. `trace=local` is a dropped file. |
| Forward pass | `/forward-pass/` | The fork; it gets the same top bar links. |

Top bar on every page: **Glass Box** (home) · Story · Runs · Forward pass · model name. "Runs" goes to the
runs section of the home page until there are more than about a dozen runs; then it gets its own page.

## Home

1. Hero: what the site is, in one sentence, and where the numbers come from.
2. Three doors: the story (with its four chapters), the runs, the forward pass.
3. Recorded runs: topic filter chips, then one card per base run: topic, whether it has model internals, size,
   title, its first "notice" line, a link, and its "what if" variants. A caption says each run happened once.
4. Make your own run: describe the app (scenario file), record it (command), open it (drop the file).
5. Topics to come.

## Run page

Top to bottom:

1. Title, topic, size, date; "one run, no randomness".
2. **Setup**: context policy, tools and where they come from, memory, decoding; each with a link to the code
   that implements it, and the command that records the run.
3. **What to notice**: the run's hand-written findings, each linking to the event that shows it. Below it,
   "How often?" stays a visible placeholder until repeated runs exist.
4. **Compare**: a run next to its "what if" variants (what the app did, the final answer).
5. **Timeline** (grouped by session and turn) and the selected event's detail, with the name of the function
   that produced the event.

A model call's detail has four tabs:

- **Changes since the previous call**: grouped by message, each labelled with its role and removed / added /
  unchanged; exact tokens and format markers behind a toggle. Text the app injected (memory, a compaction
  summary, later retrieved passages) has its own label and colour.
- **Whole document**, **What it wrote** (tokens with their alternatives).
- **Inside the model**: the layer-by-layer guess and the leave-one-out test for that call, each with its
  limits stated; disabled, with the reason, when the run has no internals. The forward-pass link says it
  uses only the last words without the app's instructions.

## Story

Four chapters in place of fourteen equal steps, then the recap:

1. **What's sent**: The chat · What's sent · Tokens
2. **The model**: The guess · Word by word
3. **The app's loop**: Tool call · The answer · No memory · Context window
4. **Inside the model**: Layer by layer · Where it looked · What if? · Your turn

Chapter 3 steps link to real runs (Tool call → the MCP run, No memory → the memory run, Context window → the
compaction run). The level switch is renamed Plain / Technical, stays in the story only, and defaults to
Technical.

## What this needs from the data (trace format 0.3, additive)

- `topic` and `notice` on a trace, written in the scenario file. A notice is a sentence and the id of the
  event that shows it. A test checks that every event exists and every quoted phrase occurs in the trace.
- Token labels `memory` and `summary` for text the app injects, so documents show it as the app's.
- `provenance.commit`: the code version that recorded the run, for exact code links.
- `traces/index.json` carries topic, first notice, sizes and variants, so the home page loads one file.

## Not in this design

Repeated runs and their counts (the slot is reserved), a separate runs page, phone-specific layouts, and any
change to the forward pass's own diagram.

## Build order (all four built, 16 Dec 2026)

1. Shared top bar, home page, addresses. `web/src/route.ts`, `shell/TopBar.tsx`, `home/Home.tsx`; the
   forward pass carries the same links in its own top bar.
2. Run page: setup, notice, grouped timeline, message diff, new labels, compare, the Inside tab.
   `web/src/explorer/` (`run.ts` derives everything from the trace; `code.ts` maps events to the code).
3. Story chapters and links to runs. `web/src/story/chapters.ts`.
4. Opening a dropped trace file. It stays in the tab's memory; a reload asks for the file again.

Decisions made while building:

- With no event in the address, a run opens on the first thing to notice.
- A run and its variants are compared over the turns they all have; a run that goes on longer says so.
- An archived run (`traces/compare/`) opens, but is not compared with current runs and shows no record
  command, because its scenario has changed since.
- Code links point at the commit that recorded the run when the trace has one, else at `main`.

## Adding a topic later (for example retrieval)

Add the harness part and its trace events, record a scenario with a `topic` and `notice`, teach
`web/src/explorer/events.ts` to describe the new events and `web/src/explorer/code.ts` where they are
produced, and add the topic's label and colour in `web/src/topics.ts`. The home page, the run page and the
diff need no other change.
