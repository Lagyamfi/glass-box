/* The run page: one recorded run, from how the app was set up to every event and exactly what the model read.
 *
 * Top to bottom: what the run is, how the app was set up (with links to the code), what to notice, the run
 * next to its "what if" variants, then every step. The address holds the run, the selected event and the
 * tab, so any view can be linked to. */
import { useEffect, useMemo, useState } from "react";
import type { ModelCall, Token, Trace } from "../trace/schema.gen";
import { isLocal, loadFamily, loadTrace, useAsync } from "../trace/load";
import { fmt, groupTokens, pct, prob, showToken } from "../trace/derive";
import { InsideCall } from "../inside";
import { href, navigate, useRoute } from "../route";
import { Link, TopBar } from "../shell/TopBar";
import { modelName, topicOf } from "../topics";
import { diffBlocks, type BlockOp } from "./blocks";
import { codeLabel, codeUrl, producer, treeUrl, type CodeRef } from "./code";
import { cleanup, countOps, diffTokens, type Op } from "./diff";
import { describe, previousCall, type Event } from "./events";
import { groupTimeline, recordCommand, runFacts, setupRows, summarise, turnOf, userTurns } from "./run";

const FOLD = 14; // unchanged tokens kept visible at each end of a long unchanged run
const TABS = ["changes", "document", "output", "inside"] as const;
type Tab = (typeof TABS)[number];
type Select = (event: string, tab?: Tab) => void;

type Segment = Token["segment"];
const SEGMENT: Record<Segment, string> = {
  system: "Instructions (system prompt)",
  tools: "Tool menu",
  user: "User message",
  assistant: "Assistant reply",
  tool_call: "Tool request, written by the model",
  tool_result: "Tool result, pasted in by the app",
  memory: "Saved memories, added by the app",
  summary: "Summary, added by the app in place of older messages",
  frame: "Format markers",
};
const seg = (s: Segment) => ({ "--c": `var(--c-${s})` }) as React.CSSProperties;

export default function RunPage() {
  const route = useRoute();
  if (route.view !== "run") return null;
  return <Run key={route.trace} path={route.trace} wanted={route.event} tab={route.tab} />; // a new run starts from scratch
}

function Run({ path, wanted, tab }: { path: string; wanted?: string; tab?: string }) {
  const { data: loaded, error } = useAsync(() => loadTrace(path), [path]);
  const sel = loaded && (loaded.events.find((e) => e.id === wanted) ?? defaultEvent(loaded));
  const select: Select = (event, tab) => navigate({ view: "run", trace: path, event, tab }, true);
  const jump: Select = (event, tab) => {
    select(event, tab);
    requestAnimationFrame(() => document.getElementById("step")?.scrollIntoView({ behavior: "smooth", block: "start" }));
  };

  useEffect(() => { document.title = loaded ? `${loaded.title} · Glass Box` : "Glass Box"; }, [loaded]);

  const topic = topicOf(loaded?.topic);
  return (
    <>
      <TopBar here="runs" model={loaded && modelName(loaded.model.id)}>
        <div className="runhead">
          <p className="crumb"><Link to={{ view: "home", anchor: "runs" }}>Runs</Link>{loaded?.topic ? <> / {topic.label}</> : null}</p>
          <h1>{loaded?.title ?? (error ? "This run could not be opened" : "Loading the run…")}</h1>
          {loaded?.variant && <p className="whatif">What if: {loaded.variant.change}</p>}
          {loaded && <p className="facts">{runFacts(loaded).join(" · ")}</p>}
        </div>
      </TopBar>
      <main className="pad page"><div className="wrap run">
        {error && <p role="alert">{error} <Link to={{ view: "home", anchor: "runs" }}>Back to the runs</Link></p>}
        {loaded && sel && (
          <>
            <Setup trace={loaded} archived={path.includes("/")} />
            <Notice trace={loaded} path={path} sel={sel.id} jump={jump} />
            <Compare trace={loaded} path={path} />
            <section aria-labelledby="h-steps" id="steps">
              <h2 id="h-steps">Every step</h2>
              <div className="ex-main">
                <Timeline trace={loaded} sel={sel.id} select={select} />
                <div className="ex-detail" id="step" aria-live="polite">
                  <Detail trace={loaded} event={sel} tab={tab} select={select} />
                </div>
              </div>
            </section>
          </>
        )}
      </div></main>
    </>
  );
}

/** What is selected when the address names no event: the first thing worth noticing, else the first model call. */
function defaultEvent(trace: Trace): Event | undefined {
  const first = trace.notice?.[0]?.event;
  return trace.events.find((e) => e.id === first) ?? trace.events.find((e) => e.type === "model_call") ?? trace.events[0];
}

/* ---- setup ------------------------------------------------------------------------------------- */

function CodeLinks({ refs, commit }: { refs: CodeRef[]; commit?: string | null }) {
  if (!refs.length) return null;
  return <span className="code">{refs.map((r) => <a key={codeLabel(r)} href={codeUrl(r, commit)} target="_blank" rel="noreferrer">{codeLabel(r)}</a>)}</span>;
}

function Setup({ trace, archived }: { trace: Trace; archived: boolean }) {
  const cmd = recordCommand(trace);
  const commit = trace.provenance.commit;
  return (
    <section className="setup" aria-labelledby="h-setup">
      <h2 id="h-setup">How the app was set up</h2>
      <dl>
        {setupRows(trace).map((r) => (
          <div key={r.label}>
            <dt>{r.label}</dt>
            <dd>{r.text} <CodeLinks refs={r.code} commit={commit} /></dd>
          </div>
        ))}
      </dl>
      {trace.provenance.notes?.length ? <p className="note">{trace.provenance.notes.join(" ")}</p> : null}
      {archived && <p className="note">An archived recording, kept to compare models. The scenario has changed since it was made, so recording it again gives a different run.</p>}
      {cmd && !isLocal(trace) && !archived && (
        <p className="cmd">
          <span>Record it yourself, from the <code>pipeline</code> folder:</span> <code>{cmd}</code>
          {commit && <small>This recording was made with code version <a href={treeUrl(commit)} target="_blank" rel="noreferrer">{commit.slice(0, 7)}</a>.</small>}
        </p>
      )}
    </section>
  );
}

/* ---- what to notice ---------------------------------------------------------------------------- */

function Notice({ trace, path, sel, jump }: { trace: Trace; path: string; sel: string; jump: Select }) {
  const lines = trace.notice ?? [];
  if (!lines.length) return null;
  return (
    <section className="notice" aria-labelledby="h-notice">
      <h2 id="h-notice">What to notice</h2>
      <ol>
        {lines.map((n, i) => {
          const e = trace.events.find((x) => x.id === n.event);
          return (
            <li key={i} aria-current={n.event === sel ? "true" : undefined}>
              <span>{n.text}</span>
              {e && (
                <a href={href({ view: "run", trace: path, event: e.id })}
                  onClick={(c) => { if (c.metaKey || c.ctrlKey || c.shiftKey) return; c.preventDefault(); jump(e.id); }}>
                  {n.event === sel ? "Shown below" : `See it: ${describe(e).title.toLowerCase()}`} <small className="mono">{e.id}</small>
                </a>
              )}
            </li>
          );
        })}
      </ol>
      <p className="howoften">
        <b>How often?</b> This is one recording{trace.harness.sampling?.strategy === "greedy" ? ", made with no randomness: recording it again gives the same result" : ""}.
        How often the same thing happens when the wording or the randomness changes has not been measured yet.
      </p>
    </section>
  );
}

/* ---- compare ----------------------------------------------------------------------------------- */

function Compare({ trace, path }: { trace: Trace; path: string }) {
  const { data: family } = useAsync(() => loadFamily(trace, path), [path]);
  if (!family || family.length < 2) return null;
  const shared = Math.min(...family.map((m) => userTurns(m.trace))); // runs are compared over the turns they all have
  return (
    <section aria-labelledby="h-compare">
      <h2 id="h-compare">Compare with “what if”</h2>
      <p className="lead">The same conversation recorded again with one thing changed. Each column is derived from that run’s own events.</p>
      <div className="compare">
        {family.map(({ path: to, trace: t }) => {
          const s = summarise(t, shared);
          const here = t === trace;
          return (
            <article key={t.id} className={here ? "here" : ""}>
              <p className="tags">
                <span className="tag soft">{t.variant ? "What if" : "Original"}</span>
                {here && <span className="tag" style={{ background: "var(--acc)" }}>this run</span>}
              </p>
              <h3>{t.variant ? t.variant.change : t.title}</h3>
              {s.did.length > 0 && <ul>{s.did.map((d, i) => <li key={i}>{d}</li>)}</ul>}
              {s.answer && <blockquote><small>Answer to “{s.question}”</small>{s.answer}</blockquote>}
              {s.moreTurns > 0 && <p className="note">This run goes on for {s.moreTurns} more turn{s.moreTurns === 1 ? "" : "s"}, not compared here.</p>}
              {!here && <Link className="open" to={{ view: "run", trace: to }}>Open this run →</Link>}
            </article>
          );
        })}
      </div>
    </section>
  );
}

/* ---- timeline ---------------------------------------------------------------------------------- */

function Timeline({ trace, sel, select }: { trace: Trace; sel: string; select: Select }) {
  const sections = useMemo(() => groupTimeline(trace.events), [trace]);
  const [closed, setClosed] = useState<Set<string>>(new Set());
  useEffect(() => setClosed(new Set()), [trace]);
  const toggle = (key: string) => setClosed((c) => { const n = new Set(c); if (n.has(key)) n.delete(key); else n.add(key); return n; });
  return (
    <nav className="ex-tl" aria-label="Every step of the run">
      {sections.map((s) => (
        <div key={s.key} className="ex-sec">
          {s.title && <h3>{s.title}</h3>}
          {s.turns.map((t) => {
            const key = `${s.key}/${t.key}`;
            const open = !closed.has(key) || t.events.some((e) => e.id === sel);
            return (
              <div key={key} className="ex-turn">
                <button className="ex-th" aria-expanded={open} onClick={() => toggle(key)}>
                  <b>{t.title}</b>{t.note && <span>{t.note}</span>}
                </button>
                {open && (
                  <ol>
                    {t.events.map((e) => {
                      const d = describe(e);
                      return (
                        <li key={e.id}>
                          <button className="ex-ev" aria-current={e.id === sel ? "true" : undefined} onClick={() => select(e.id)}>
                            <i style={{ background: d.color }} />
                            <b>{d.title}</b>
                            {d.detail && <span>{d.detail}</span>}
                          </button>
                        </li>
                      );
                    })}
                  </ol>
                )}
              </div>
            );
          })}
        </div>
      ))}
    </nav>
  );
}

/* ---- one event --------------------------------------------------------------------------------- */

function Detail({ trace, event, tab, select }: { trace: Trace; event: Event; tab?: string; select: Select }) {
  const d = describe(event);
  const turn = turnOf(trace.events, event.id);
  const code = producer(event);
  return (
    <div className="panel">
      <div className="ptitle"><h3>{d.title}</h3><small className="mono">{event.id}{turn ? ` · turn ${turn}` : ""}</small></div>
      <EventBody trace={trace} event={event} tab={tab} select={select} />
      {code && <p className="note codeline">The code that did this: <CodeLinks refs={[code]} commit={trace.provenance.commit} /></p>}
    </div>
  );
}

function EventBody({ trace, event, tab, select }: { trace: Trace; event: Event; tab?: string; select: Select }) {
  switch (event.type) {
    case "model_call":
      return <CallDetail trace={trace} call={event} tab={tab} select={select} />;
    case "user_message":
    case "assistant_message":
      return <p className="ex-text">{event.text}</p>;
    case "session_start":
      return <p>The app starts a new message list with only its instructions{trace.harness.memory ? " (plus any saved memories)" : ""}. The model keeps nothing between calls: what it knows in this session is whatever the app puts in the document.</p>;
    case "memory_read":
      return event.items.length
        ? <><p>The app pasted these into the instructions before the first model call of the session:</p><ul>{event.items.map((i) => <li key={i}>{i}</li>)}</ul><Next trace={trace} after={event.id} kind="model_call" select={select} label="See them in the document" tab="document" /></>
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
                ? <>Tool definitions written into the app, answered from made-up results so the run can be repeated.</>
                : event.source === "memory"
                  ? <>The app gives the model a tool to save memories.</>
                  : <>Python functions offered as tools; the app runs them itself.</>}
          </p>
          {event.tools.map((t) => (
            <div key={t.name} className="blk" style={seg("tools")}>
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
              : event.mocked ? <>A made-up result written for this demo, not live data.</>
              : event.source === "python" ? <>The app ran a Python function and pastes its return value into the next document.</>
              : <>The app pastes this into the next document.</>}
          </p>
          <pre className="ex-json">{JSON.stringify(event.content, null, 2)}</pre>
          <McpLog messages={event.messages} />
          <Next trace={trace} after={event.id} kind="model_call" select={select} label="See what the next call read" tab="changes" />
        </>
      );
    case "context_event":
      return (
        <>
          <Budget before={event.tokens_before} after={event.tokens_after} budget={event.budget} />
          <p>
            {event.kind === "compaction"
              ? <>The next document would have been over budget, so the app asked the model to summarise the {event.removed_messages} older messages and put the summary in their place.</>
              : <>The next document would have been over budget, so the app dropped the {event.removed_messages} oldest messages (whole exchanges, so no tool call loses its result).</>}
          </p>
          {event.note && <p className="note">{event.note}</p>}
          {event.summary && <div className="blk" style={seg("summary")}><h4>Summary written by the model</h4><p>{event.summary}</p></div>}
          <p className="acts">
            {event.model_call_id && <button className="btn" onClick={() => select(event.model_call_id!)}>The summarising call</button>}
            <Next trace={trace} after={event.id} kind="model_call" select={select} label="What the next call read" tab="changes" />
          </p>
        </>
      );
  }
}

function Next({ trace, after, kind, select, label, tab }: { trace: Trace; after: string; kind: Event["type"]; select: Select; label: string; tab?: Tab }) {
  const i = trace.events.findIndex((e) => e.id === after);
  const next = trace.events.slice(i + 1).find((e) => e.type === kind);
  return next ? <button className="btn" onClick={() => select(next.id, tab)}>{label}</button> : null;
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
    <div className="ex-budget" role="img" aria-label={`${before} tokens before, ${after} after; the budget is ${budget}`}>
      <div><span>before</span><div className="ex-bar over"><div style={{ width: w(before) }} /></div><b>{fmt(before ?? 0)}</b></div>
      <div><span>after</span><div className="ex-bar"><div style={{ width: w(after) }} /></div><b>{fmt(after ?? 0)}</b></div>
      <div className="ex-limit" style={{ left: `calc(4.5em + (100% - 9em) * ${budget / max})` }} title={`budget ${budget}`} />
      <small>The line marks the budget: {fmt(budget)} tokens.</small>
    </div>
  );
}

/* ---- a model call ------------------------------------------------------------------------------ */

function CallDetail({ trace, call, tab, select }: { trace: Trace; call: ModelCall; tab?: string; select: Select }) {
  const prev = useMemo(() => previousCall(trace.events, call as Extract<Event, { type: "model_call" }>), [trace, call]);
  const hasInside = !isLocal(trace) && !!trace.attachments?.some((a) => a.kind === "internals");
  const available: Tab[] = [...(prev ? ["changes" as const] : []), "document", "output", ...(hasInside ? ["inside" as const] : [])];
  const view: Tab = available.includes(tab as Tab) ? (tab as Tab) : available[0];
  const show = (t: Tab) => select(call.id, t);
  const budget = trace.harness.context?.budget;
  const tokens = call.input.tokens ?? [];
  return (
    <>
      <div className="stats">
        <div className="stat"><b>{fmt(call.input.token_count ?? tokens.length)}</b><span>tokens read{budget ? ` of ${fmt(budget)} allowed` : ""}</span></div>
        <div className="stat"><b>{fmt(call.output.steps?.length ?? 0)}</b><span>tokens written</span></div>
        <div className="stat"><b>{(call.output.stop_reason ?? "unknown").replace("_", " ")}</b><span>why it stopped</span></div>
        {call.timing?.duration_ms != null && <div className="stat"><b>{(call.timing.duration_ms / 1000).toFixed(1)} s</b><span>on the recording machine</span></div>}
      </div>
      {call.purpose === "compaction" && <p className="note">The app made this call for itself: the model is asked to summarise older messages, with no tools offered. The user never sees it.</p>}
      <div className="seg ex-views" role="group" aria-label="Show">
        {prev && <button aria-pressed={view === "changes"} onClick={() => show("changes")}>Changes since {prev.id}</button>}
        <button aria-pressed={view === "document"} onClick={() => show("document")}>Whole document</button>
        <button aria-pressed={view === "output"} onClick={() => show("output")}>What it wrote</button>
        <button aria-pressed={view === "inside"} disabled={!hasInside} onClick={() => show("inside")}>Inside the model</button>
      </div>
      {!hasInside && (
        <p className="note">
          Inside the model: {isLocal(trace) ? "not available for a file opened from your computer." : <>not recorded for this run. It is a separate, slower job (<code>python -m glassbox.internals</code> on the trace).</>}
        </p>
      )}
      {view === "changes" && prev && <Changes before={prev.input.tokens ?? []} after={tokens} prev={prev.id} />}
      {view === "document" && <Document tokens={tokens} />}
      {view === "output" && <Output call={call} />}
      {view === "inside" && <InsideCall trace={trace} call={call} />}
    </>
  );
}

function Legend({ tokens }: { tokens: Token[] }) {
  const present = (Object.keys(SEGMENT) as Segment[]).filter((s) => tokens.some((t) => t.segment === s));
  return <p className="legend">{present.map((s) => <span key={s}><i style={{ background: `var(--c-${s})` }} />{SEGMENT[s]}</span>)}</p>;
}

function Document({ tokens }: { tokens: Token[] }) {
  return (
    <>
      <p className="note">Everything the model read for this call, as one text. Colours show which part of the app’s message list each piece came from.</p>
      <Legend tokens={tokens} />
      <pre className="raw ex-doc">
        {groupTokens(tokens).map((g, i) => <span key={i} className={g.segment === "frame" ? "frame" : ""} style={seg(g.segment)}>{g.text}</span>)}
      </pre>
    </>
  );
}

/** What changed since the previous call: message by message first, the exact tokens on request. */
function Changes({ before, after, prev }: { before: Token[]; after: Token[]; prev: string }) {
  const [exact, setExact] = useState(false);
  const blocks = useMemo(() => diffBlocks(before, after), [before, after]);
  const ops = useMemo(() => (exact ? cleanup(diffTokens(before, after)) : []), [exact, before, after]);
  const n = (k: BlockOp["kind"]) => blocks.filter((b) => b.kind === k).length;
  const c = exact ? countOps(ops) : null;
  return (
    <>
      <p className="note">
        The model re-reads the whole document on every call; only the app changes it. Compared with {prev}:{" "}
        {c ? <>{fmt(c.add)} tokens added, {fmt(c.del)} removed, {fmt(c.same)} unchanged.</>
          : <>{n("add")} part{n("add") === 1 ? "" : "s"} added, {n("del")} removed, {n("same")} unchanged.</>}
      </p>
      <div className="seg" role="group" aria-label="Level of detail">
        <button aria-pressed={!exact} onClick={() => setExact(false)}>By message</button>
        <button aria-pressed={exact} onClick={() => setExact(true)}>Exact tokens</button>
      </div>
      {exact
        ? <pre className="raw ex-doc">{ops.map((o, i) => <OpRun key={i} op={o} />)}</pre>
        : <div className="mdiff">{blocks.map((b, i) => <BlockRow key={i} op={b} />)}</div>}
    </>
  );
}

const KIND = { add: "Added", del: "Removed", same: "Unchanged" } as const;

function BlockRow({ op }: { op: BlockOp }) {
  const [open, setOpen] = useState(false);
  const { block, kind } = op;
  const long = block.text.length > 160;
  const folded = kind === "same" && long && !open;
  return (
    <div className={`mb mb-${kind}`} style={seg(block.segment)}>
      <h4><b>{KIND[kind]}</b> {SEGMENT[block.segment]} <small>{fmt(block.tokens)} tokens</small></h4>
      <p>{folded ? `${block.text.slice(0, 140).trimEnd()}…` : block.text}</p>
      {kind === "same" && long && <button className="ex-fold" onClick={() => setOpen(!open)}>{open ? "Show less" : "Show all of it"}</button>}
    </div>
  );
}

function OpRun({ op }: { op: Op }) {
  const [open, setOpen] = useState(false);
  const cls = op.kind === "same" ? "" : `d-${op.kind}`;
  const span = (ts: Token[], k: string) => ts.map((t, i) => <span key={`${k}${i}`} className={`${cls}${t.segment === "frame" ? " frame" : ""}`} style={seg(t.segment)}>{t.text}</span>);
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
  useEffect(() => setK(0), [call.id]);
  const s = steps[Math.min(k, steps.length - 1)];
  return (
    <>
      <p className="note">Pick a token to see the alternatives the model weighed at that step.</p>
      <div className="chips">
        {steps.map((st, i) => (
          <button key={i} className={`chip${i === k ? " sel" : ""}`} style={seg(st.token.segment)} onClick={() => setK(i)}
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
