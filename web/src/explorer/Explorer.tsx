/* Trace explorer: any recorded run, event by event, with exactly what each model call read.
 *
 * The left column is the timeline the app went through (sessions, tool discovery, memory, model
 * calls, tool calls, context changes). The right column shows the selected event; for a model call,
 * what changed in the document since the previous call is shown token by token. */
import { useEffect, useMemo, useState } from "react";
import type { ModelCall, Token, Trace } from "../trace/schema.gen";
import { fetchJson, loadTrace, useAsync, type IndexEntry } from "../trace/load";
import { fmt, groupTokens, pct, prob, showToken } from "../trace/derive";
import { describe, previousCall, type Event } from "./events";
import { cleanup, countOps, diffTokens, type Op } from "./diff";

const BASE = import.meta.env.BASE_URL;
const FOLD = 14; // unchanged tokens kept visible at each end of a long unchanged run

function setUrl(path: string, event: string | null) {
  const q = new URLSearchParams({ view: "explore", trace: path });
  if (event) q.set("event", event);
  history.replaceState(null, "", `?${q}`);
}

export default function Explorer() {
  const params = new URLSearchParams(location.search);
  const [path, setPath] = useState(params.get("trace") ?? "accra-umbrella.json");
  const [sel, setSel] = useState<string | null>(params.get("event"));
  const index = useAsync(() => fetchJson<{ traces: IndexEntry[] }>("index.json"), []);
  const { data: trace, error } = useAsync(() => loadTrace(path), [path]);

  useEffect(() => setUrl(path, sel), [path, sel]);
  useEffect(() => {
    if (trace && (!sel || !trace.events.some((e) => e.id === sel)))
      setSel(trace.events.find((e) => e.type === "model_call")?.id ?? trace.events[0]?.id ?? null);
  }, [trace, sel]);

  const event = trace?.events.find((e) => e.id === sel);
  return (
    <>
      <header className="pad">
        <div className="wrap">
          <div className="hrow">
            <div>
              <h1>Trace explorer</h1>
              <p>Every step the app took, and exactly what the model read each time.</p>
            </div>
            <a className="ex-back" href={BASE}>← The story</a>
          </div>
          <div className="ex-pick">
            <label htmlFor="ex-trace">Run</label>
            <select id="ex-trace" value={path} onChange={(e) => { setPath(e.target.value); setSel(null); }}>
              {(index.data?.traces ?? [{ path, title: path, model: "", id: path } as IndexEntry]).map((t) => (
                <option key={t.path} value={t.path}>
                  {t.title}{t.variant ? ` (what if: ${t.variant.change})` : ""} · {t.model.split("/").pop()}
                </option>
              ))}
            </select>
          </div>
        </div>
      </header>
      <div className="pad"><div className="wrap">
        {error && <p role="alert">{error}</p>}
        {trace && <Summary trace={trace} />}
        {trace && (
          <div className="ex-main">
            <ol className="ex-tl" aria-label="Timeline">
              {trace.events.map((e) => {
                const d = describe(e);
                return (
                  <li key={e.id}>
                    <button className="ex-ev" aria-current={e.id === sel ? "true" : undefined} onClick={() => setSel(e.id)}>
                      <i style={{ background: d.color }} />
                      <b>{d.title}</b>
                      {d.detail && <span>{d.detail}</span>}
                    </button>
                  </li>
                );
              })}
            </ol>
            <section className="ex-detail" aria-live="polite">
              {event && <Detail trace={trace} event={event} select={setSel} />}
            </section>
          </div>
        )}
      </div></div>
    </>
  );
}

function Summary({ trace }: { trace: Trace }) {
  const h = trace.harness;
  const calls = trace.events.filter((e) => e.type === "model_call").length;
  const ctx = h.context ? `${h.context.kind === "compact" ? "compaction" : "truncation"} at ${fmt(h.context.budget ?? 0)} tokens` : "no limit set by the app";
  return (
    <div className="ex-sum">
      <span><b>Model</b> {trace.model.id}</span>
      <span><b>App</b> {h.name}</span>
      <span><b>Tools</b> {(h.tools ?? []).map((t) => t.name).join(", ") || "none"}</span>
      <span><b>Context</b> {ctx}</span>
      <span><b>Memory</b> {h.memory ? "on" : "off"}</span>
      <span><b>Model calls</b> {calls}</span>
      {trace.provenance.notes?.length ? <span className="ex-notes">{trace.provenance.notes.join(" ")}</span> : null}
    </div>
  );
}

function Detail({ trace, event, select }: { trace: Trace; event: Event; select: (id: string) => void }) {
  const d = describe(event);
  return (
    <div className="panel">
      <div className="ptitle"><h3>{d.title}</h3><small className="mono">{event.id}</small></div>
      <EventBody trace={trace} event={event} select={select} />
    </div>
  );
}

function EventBody({ trace, event, select }: { trace: Trace; event: Event; select: (id: string) => void }) {
  switch (event.type) {
    case "model_call":
      return <CallDetail trace={trace} call={event} />;
    case "user_message":
    case "assistant_message":
      return <p className="ex-text">{event.text}</p>;
    case "session_start":
      return <p>The app starts a new message list with only its instructions{trace.harness.memory ? " (plus any saved memories)" : ""}. The model keeps nothing between calls: what it knows in this session is whatever the app puts in the document.</p>;
    case "memory_read":
      return event.items.length
        ? <><p>The app pasted these into the hidden instructions before the first model call of the session:</p><ul>{event.items.map((i) => <li key={i}>{i}</li>)}</ul></>
        : <p>Memory is on, but nothing has been saved yet, so the instructions are unchanged.</p>;
    case "memory_write":
      return <><p>The model asked to remember this with a tool call; the app stored it. It will reach the model again only by being pasted into a later document.</p><p className="ex-text">{event.item}</p></>;
    case "tool_discovery":
      return (
        <>
          <p>
            {event.source === "mcp"
              ? <>The app is an MCP client: it started the server <b>{event.server}</b>, introduced itself and asked which tools it offers. The answer becomes part of the tool menu in every document. The model never talks to the server.</>
              : event.source === "mock"
                ? <>Tool definitions written into the app, answered from recorded results so the demo is repeatable.</>
                : event.source === "memory"
                  ? <>The app gives the model a tool to save memories.</>
                  : <>Python functions offered as tools; the app runs them itself.</>}
          </p>
          {event.tools.map((t) => (
            <div key={t.name} className="blk" style={{ "--c": "var(--c-tools)" } as React.CSSProperties}>
              <h4>{t.name}</h4><p>{t.description}</p>
              <pre className="ex-json">{JSON.stringify(t.parameters, null, 2)}</pre>
            </div>
          ))}
          <McpLog messages={event.messages} />
        </>
      );
    case "tool_call":
      return (
        <>
          <p>The model wrote this text; the app recognised it as a request and parsed it:</p>
          {event.raw && <pre className="ex-json">{event.raw}</pre>}
          <pre className="ex-json">{JSON.stringify(event.arguments, null, 2)}</pre>
          <Next trace={trace} after={event.id} kind="tool_result" select={select} label="See the result" />
        </>
      );
    case "tool_result":
      return (
        <>
          <p>
            {event.source === "mcp" ? <>The app forwarded the call to MCP server <b>{event.server}</b> (tools/call) and pastes the answer into the next document.</>
              : event.mocked ? <>A recorded demo result, not live data.</>
              : event.source === "python" ? <>The app ran a Python function and pastes its return value into the next document.</>
              : <>The app pastes this into the next document.</>}
          </p>
          <pre className="ex-json">{JSON.stringify(event.content, null, 2)}</pre>
          <McpLog messages={event.messages} />
        </>
      );
    case "context_event":
      return (
        <>
          <Budget before={event.tokens_before} after={event.tokens_after} budget={event.budget} />
          <p>
            {event.kind === "compaction"
              ? <>The next document would have been over budget, so the app asked the model to summarise the {event.removed_messages} older messages and replaced them with that summary.</>
              : <>The next document would have been over budget, so the app dropped the {event.removed_messages} oldest messages (whole exchanges, so no tool call loses its result).</>}
          </p>
          {event.note && <p className="note">{event.note}</p>}
          {event.summary && <div className="blk" style={{ "--c": "var(--c-system)" } as React.CSSProperties}><h4>Summary written by the model</h4><p>{event.summary}</p></div>}
          {event.model_call_id && <button className="btn" onClick={() => select(event.model_call_id!)}>See the summarising call</button>}
        </>
      );
  }
}

function Next({ trace, after, kind, select, label }: { trace: Trace; after: string; kind: Event["type"]; select: (id: string) => void; label: string }) {
  const i = trace.events.findIndex((e) => e.id === after);
  const next = trace.events.slice(i + 1).find((e) => e.type === kind);
  return next ? <button className="btn" onClick={() => select(next.id)}>{label}</button> : null;
}

function McpLog({ messages }: { messages?: { direction: "to_server" | "from_server"; payload: Record<string, unknown> }[] }) {
  if (!messages?.length) return null;
  return (
    <details className="ex-mcp" open>
      <summary>MCP messages ({messages.length})</summary>
      {messages.map((m, i) => (
        <details key={i}>
          <summary className="mono">{m.direction === "to_server" ? "app → server" : "server → app"} · {String(m.payload.method ?? (m.payload.error ? "error" : "result"))}{m.payload.id != null ? ` #${m.payload.id}` : ""}</summary>
          <pre className="ex-json">{JSON.stringify(m.payload, null, 2)}</pre>
        </details>
      ))}
    </details>
  );
}

function Budget({ before, after, budget }: { before?: number | null; after?: number | null; budget?: number | null }) {
  if (!budget) return null;
  const max = Math.max(budget, before ?? 0, after ?? 0);
  const w = (n?: number | null) => `${((n ?? 0) / max) * 100}%`;
  return (
    <div className="ex-budget">
      <div><span>before</span><div className="ex-bar over"><div style={{ width: w(before) }} /></div><b>{fmt(before ?? 0)}</b></div>
      <div><span>after</span><div className="ex-bar"><div style={{ width: w(after) }} /></div><b>{fmt(after ?? 0)}</b></div>
      <div className="ex-limit" style={{ left: `calc(4.5em + (100% - 9em) * ${budget / max})` }} title={`budget ${budget}`} />
    </div>
  );
}

type View = "changes" | "document" | "output";

function CallDetail({ trace, call }: { trace: Trace; call: ModelCall }) {
  const prev = useMemo(() => previousCall(trace.events, call as Extract<Event, { type: "model_call" }>), [trace, call]);
  const [view, setView] = useState<View>(prev ? "changes" : "document");
  useEffect(() => setView(prev ? "changes" : "document"), [call.id, prev]);
  const budget = trace.harness.context?.budget;
  const tokens = call.input.tokens ?? [];
  return (
    <>
      <div className="stats">
        <div className="stat"><b>{fmt(call.input.token_count ?? tokens.length)}</b><span>tokens read{budget ? ` of ${fmt(budget)} allowed` : ""}</span></div>
        <div className="stat"><b>{fmt(call.output.steps?.length ?? 0)}</b><span>tokens written</span></div>
        <div className="stat"><b>{(call.output.stop_reason ?? "unknown").replace("_", " ")}</b><span>why it stopped</span></div>
        {call.timing?.duration_ms != null && <div className="stat"><b>{(call.timing.duration_ms / 1000).toFixed(1)} s</b><span>on this machine</span></div>}
      </div>
      {call.purpose === "compaction" && <p className="note">The app made this call for itself: the model is asked to summarise older messages, with no tools offered. The user never sees it.</p>}
      <div className="seg ex-views" role="group" aria-label="Show">
        {prev && <button aria-pressed={view === "changes"} onClick={() => setView("changes")}>Changes since {prev.id}</button>}
        <button aria-pressed={view === "document"} onClick={() => setView("document")}>Whole document</button>
        <button aria-pressed={view === "output"} onClick={() => setView("output")}>What it wrote</button>
      </div>
      {view === "changes" && prev && <Changes ops={cleanup(diffTokens(prev.input.tokens ?? [], tokens))} />}
      {view === "document" && <Document tokens={tokens} />}
      {view === "output" && <Output call={call} />}
    </>
  );
}

const seg = (t: Token) => ({ "--c": `var(--c-${t.segment})` }) as React.CSSProperties;

function Document({ tokens }: { tokens: Token[] }) {
  return (
    <pre className="raw ex-doc">
      {groupTokens(tokens).map((g, i) => <span key={i} className={g.segment === "frame" ? "frame" : ""} style={{ "--c": `var(--c-${g.segment})` } as React.CSSProperties}>{g.text}</span>)}
    </pre>
  );
}

function Changes({ ops }: { ops: Op[] }) {
  const c = countOps(ops);
  return (
    <>
      <p className="note"><span className="d-add">added</span> {fmt(c.add)} tokens · <span className="d-del">removed</span> {fmt(c.del)} · unchanged {fmt(c.same)}. The model re-reads the whole document every call; only the app changes it.</p>
      <pre className="raw ex-doc">{ops.map((o, i) => <OpRun key={i} op={o} />)}</pre>
    </>
  );
}

function OpRun({ op }: { op: Op }) {
  const [open, setOpen] = useState(false);
  const cls = op.kind === "same" ? "" : `d-${op.kind}`;
  const span = (ts: Token[], k: string) => ts.map((t, i) => <span key={`${k}${i}`} className={`${cls}${t.segment === "frame" ? " frame" : ""}`} style={seg(t)}>{t.text}</span>);
  if (op.kind !== "same" || open || op.tokens.length <= FOLD * 2 + 8) return <>{span(op.tokens, "t")}</>;
  return (
    <>
      {span(op.tokens.slice(0, FOLD), "a")}
      <button className="ex-fold" onClick={() => setOpen(true)}>… {fmt(op.tokens.length - FOLD * 2)} unchanged tokens …</button>
      {span(op.tokens.slice(-FOLD), "b")}
    </>
  );
}

function Output({ call }: { call: ModelCall }) {
  const steps = call.output.steps ?? [];
  const [k, setK] = useState(0);
  const s = steps[Math.min(k, steps.length - 1)];
  return (
    <>
      <p className="note">Pick a token to see the alternatives the model weighed at that step.</p>
      <div className="chips">
        {steps.map((st, i) => (
          <button key={i} className={`chip${i === k ? " sel" : ""}`} style={seg(st.token)} onClick={() => setK(i)}
            title={st.logprob != null ? pct(prob(st.logprob)) : undefined}>{showToken(st.token.text)}</button>
        ))}
      </div>
      {s && (
        <div className="bars ex-alts">
          {(s.top ?? []).slice(0, 8).map((a) => (
            <div key={a.id ?? a.text} className={a.text === s.token.text ? "win" : ""}>
              <span className="tk">{showToken(a.text, true)}</span>
              <span className="tr"><div style={{ width: `${prob(a.logprob) * 100}%` }} /></span>
              <span className="pv">{pct(prob(a.logprob))}</span>
            </div>
          ))}
        </div>
      )}
    </>
  );
}
