/* What the run page shows about a run besides its events: the timeline grouped by session and turn, how the
 * app was set up, and a short account of what the app did (for comparing a run with its "what if" variants).
 * Everything is derived from the trace. */
import type { Trace } from "../trace/schema.gen";
import { fmt } from "../trace/derive";
import { modelName } from "../topics";
import { CODE, sourceCode, type CodeRef } from "./code";
import type { Event } from "./events";

/* ---- timeline ---------------------------------------------------------------------------------- */

export interface Turn { key: string; title: string; note?: string; events: Event[] }
export interface Section { key: string; title?: string; turns: Turn[] }

const size = (e: Event) => (e.type === "model_call" ? e.input.token_count ?? e.input.tokens?.length : undefined);

/** Events grouped the way a reader thinks of them: before the conversation, then each session, then each turn. */
export function groupTimeline(events: Event[]): Section[] {
  const sessions = events.filter((e) => e.type === "session_start").length;
  const out: Section[] = [];
  let section: Section | undefined, turn: Turn | undefined, n = 0;
  const open = (key: string, title?: string) => { section = { key, title, turns: [] }; out.push(section); turn = undefined; };
  const start = (key: string, title: string) => { if (!section) open("run"); turn = { key, title, events: [] }; section!.turns.push(turn); };
  for (const e of events) {
    if (e.type === "session_start") {
      open(`s${e.session}`, sessions > 1 ? `Session ${e.session}` : undefined);
      start(`${e.id}-start`, sessions > 1 ? "A fresh document" : "The conversation starts");
    } else if (e.type === "user_message") {
      start(`t${++n}`, `Turn ${n}`);
    } else if (!turn) {
      start("before", "Before the conversation");
    }
    turn!.events.push(e);
  }
  for (const s of out) for (const t of s.turns) {
    const sizes = t.events.map(size).filter((x): x is number => x != null);
    if (sizes.length) t.note = sizes.length > 1 ? `${fmt(sizes[0])} → ${fmt(sizes[sizes.length - 1])} tokens read` : `${fmt(sizes[0])} tokens read`;
  }
  return out;
}

/** The turn (counted across the whole run) an event belongs to; 0 before the first user message. */
export function turnOf(events: Event[], id: string): number {
  let n = 0;
  for (const e of events) {
    if (e.type === "user_message") n++;
    if (e.id === id) return n;
  }
  return 0;
}

/* ---- header ------------------------------------------------------------------------------------ */

const plural = (n: number, one: string, many = `${one}s`) => `${fmt(n)} ${n === 1 ? one : many}`;

export function decoding(trace: Trace): string {
  const s = trace.harness.sampling;
  if (s?.strategy === "greedy") return "always the top guess, so no randomness";
  if (s?.strategy === "sample") return `sampled${s.temperature != null ? ` at temperature ${s.temperature}` : ""}, so another run can differ`;
  return "decoding not recorded";
}

/** The run in one line: its size, when it was recorded, and that it is a single run. */
export function runFacts(trace: Trace): string[] {
  const count = (t: Event["type"]) => trace.events.filter((e) => e.type === t).length;
  const calls = trace.events.filter((e) => e.type === "model_call");
  const compaction = calls.filter((c) => c.type === "model_call" && c.purpose === "compaction").length;
  const out: string[] = [];
  if (count("session_start") > 1) out.push(plural(count("session_start"), "session"));
  out.push(plural(count("user_message"), "user message"));
  out.push(plural(calls.length, "model call") + (compaction ? ` (${compaction} for compaction)` : ""));
  const d = trace.provenance.created ? new Date(trace.provenance.created) : null;
  if (d && !isNaN(+d)) out.push(`recorded ${d.toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric", timeZone: "UTC" })}`);
  out.push(trace.harness.sampling?.strategy === "greedy" ? "one run, no randomness" : "one run");
  return out;
}

/* ---- setup ------------------------------------------------------------------------------------- */

export interface SetupRow { label: string; text: string; code: CodeRef[] }

export function setupRows(trace: Trace): SetupRow[] {
  const h = trace.harness;
  const rows: SetupRow[] = [];

  const c = h.context;
  const window = trace.model.context_window ? ` The model itself could read ${fmt(trace.model.context_window)}.` : "";
  rows.push({
    label: "Context",
    text: !c || c.kind === "none" || !c.budget ? `No limit set by the app.${window}`
      : c.kind === "compact" ? `When the next document would pass ${fmt(c.budget)} tokens, the app asks the model to summarise the older messages and puts the summary in their place.`
      : `When the next document would pass ${fmt(c.budget)} tokens, the app drops the oldest messages.`,
    code: [CODE.context],
  });

  const found = trace.events.filter((e) => e.type === "tool_discovery" && e.source !== "memory");
  const tools: string[] = [], code: CodeRef[] = [];
  for (const d of found) {
    if (d.type !== "tool_discovery") continue;
    const names = d.tools.map((t) => t.name).join(", ");
    tools.push(d.source === "mcp" ? `${names}: found and run over MCP, on the server “${d.server}”`
      : d.source === "mock" ? `${names}: defined in the app, answered from made-up results so the run can be repeated`
      : `${names}: a Python function the app runs itself`);
    const ref = sourceCode(d.source, "call");
    if (ref) code.push(ref);
    if (d.source === "mcp" && d.server === "weather") code.push({ file: "servers/weather.py" });
  }
  if (!found.length && h.tools?.length) tools.push(h.tools.map((t) => t.name).join(", "));
  rows.push({ label: "Tools", text: tools.map((t) => `${t}.`).join(" ") || "None.", code });

  rows.push({
    label: "Memory",
    text: h.memory ? "On. The model can save a note with the “remember” tool; the app pastes saved notes into the instructions of later sessions." : "Off. Nothing is carried from one session to the next.",
    code: h.memory ? [CODE.memory] : [],
  });

  rows.push({
    label: "Model",
    text: `${modelName(trace.model.id)}${trace.model.layers ? `, ${trace.model.layers} layers` : ""}; ${decoding(trace)}.`,
    code: [CODE.model],
  });
  rows.push({ label: "The loop", text: "One user message through to the answer: fit the context, call the model, run any tool it asks for, repeat.", code: [CODE.loop] });
  return rows;
}

const DEFAULT_MODEL = "ibm-granite/granite-4.0-1b";

/** The command that records this run again, from the pipeline folder. */
export function recordCommand(trace: Trace): string | null {
  if (trace.provenance.kind !== "recorded") return null;
  const scenario = trace.variant?.of ?? trace.id;
  return `python -m glassbox.record scenarios/${scenario}.json${trace.variant?.key ? ` --variant ${trace.variant.key}` : ""}${trace.model.id === DEFAULT_MODEL ? "" : ` --model ${trace.model.id}`}`;
}

/* ---- what the app did (for comparing runs) ------------------------------------------------------ */

export interface RunSummary { did: string[]; question?: string; answer?: string; moreTurns: number }

const times = (n: number) => (n === 1 ? "once" : n === 2 ? "twice" : `${n} times`);
const clip = (s: string, n: number) => (s.length > n ? `${s.slice(0, n - 1)}…` : s);
const value = (v: unknown) => (typeof v === "string" ? `“${v}”` : JSON.stringify(v));

/** An object as "key value, key value", leaving out entries the reader has just seen. */
function fields(v: unknown, seen: Record<string, unknown> = {}, n = 120): string {
  if (v === null || typeof v !== "object" || Array.isArray(v)) return clip(value(v), n);
  const parts = Object.entries(v).filter(([k, x]) => JSON.stringify(seen[k]) !== JSON.stringify(x)).map(([k, x]) => `${k} ${value(x)}`);
  return clip(parts.join(", "), n);
}

export const userTurns = (trace: Trace) => trace.events.filter((e) => e.type === "user_message").length;

/** What the app did in the first `turns` turns, and the answer the user saw at the end of them. */
export function summarise(trace: Trace, turns = Infinity): RunSummary {
  const did: string[] = [];
  const all = trace.events;
  const total = userTurns(trace);
  const ev = all.filter((e) => turnOf(all, e.id) <= turns);

  const ctx = ev.filter((e) => e.type === "context_event");
  for (const kind of ["compaction", "truncation"] as const) {
    const these = ctx.filter((e) => e.type === "context_event" && e.kind === kind);
    if (!these.length) continue;
    const at = these.map((e) => turnOf(all, e.id));
    const steps = these.map((e) => (e.type === "context_event" ? `${e.tokens_before} → ${e.tokens_after}` : "")).join(" and ");
    did.push(`${kind === "compaction" ? "Summarised older messages" : "Dropped the oldest messages"} ${times(these.length)}, at turn${at.length > 1 ? "s" : ""} ${at.join(" and ")}: ${steps} tokens.`);
  }
  if (trace.harness.context?.budget && !ctx.length) did.push("The documents stayed under the budget; nothing was removed.");

  for (const e of ev) {
    if (e.type !== "tool_call") continue;
    const r = ev.find((x) => x.type === "tool_result" && x.tool_call_id === e.id);
    if (r?.type === "tool_result" && r.source === "memory") continue; // told below, as what was saved
    did.push(`Ran ${e.name} with ${fields(e.arguments)}${r && r.type === "tool_result" ? `; got ${fields(r.content, e.arguments)}` : ""}.`);
  }

  if (trace.harness.memory) {
    const saved = ev.filter((e) => e.type === "memory_write");
    did.push(saved.length ? `Saved to memory: ${saved.map((e) => (e.type === "memory_write" ? `“${e.item}”` : "")).join(", ")}.` : "Saved nothing to memory.");
  }

  const last = <T extends Event["type"]>(t: T) => ev.filter((e): e is Extract<Event, { type: T }> => e.type === t).pop();
  return { did, question: last("user_message")?.text.trim(), answer: last("assistant_message")?.text.trim(), moreTurns: Math.max(0, total - Math.min(turns, total)) };
}
