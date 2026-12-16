/* Home: three ways in, the recorded runs by topic, and how to make your own run. */
import { useRef, useState } from "react";
import { FORWARD_PASS, navigate } from "../route";
import { Link, TopBar } from "../shell/TopBar";
import { CHAPTERS, STEP_IDS } from "../story/chapters";
import { LOCAL, loadIndex, openLocalTrace, useAsync, type IndexEntry } from "../trace/load";
import { modelName, topicOf, TOPICS } from "../topics";

/** A run's size and setting in a few words, for its card. */
export function runFacts(e: IndexEntry): string {
  const parts: string[] = [];
  if ((e.sessions ?? 1) > 1) parts.push(`${e.sessions} sessions`);
  if (e.model_calls) parts.push(`${e.model_calls} model calls`);
  if (e.context?.budget) parts.push(`budget ${e.context.budget} tokens`);
  if (e.tool_sources?.includes("mcp")) parts.push("tools over MCP");
  else if (e.tool_sources?.includes("mock")) parts.push("mocked tool results");
  else if (e.tool_sources?.includes("python")) parts.push("live tools");
  return parts.join(" · ");
}

export function OpenTraceButton() {
  const input = useRef<HTMLInputElement>(null);
  const [error, setError] = useState<string | null>(null);
  const open = async (file?: File) => {
    if (!file) return;
    try {
      await openLocalTrace(file);
      navigate({ view: "run", trace: LOCAL });
    } catch (e) {
      setError(String((e as Error).message ?? e));
    }
  };
  return (
    <>
      <button className="btn" onClick={() => input.current?.click()}>Open a trace file…</button>
      <input ref={input} type="file" accept=".json,application/json" hidden
        onChange={(e) => { void open(e.target.files?.[0]); e.target.value = ""; }} />
      {error && <p role="alert" className="note">{error}</p>}
    </>
  );
}

export default function Home() {
  const { data: index, error } = useAsync(loadIndex, []);
  const [topic, setTopic] = useState<string | null>(null);
  const [over, setOver] = useState(false);
  const [dropError, setDropError] = useState<string | null>(null);
  const bases = (index ?? []).filter((e) => !e.variant);
  const variantsOf = (id: string) => (index ?? []).filter((e) => e.variant?.of === id);
  const count = (t: string | null) => (index ?? []).filter((e) => !t || (e.topic ?? bases.find((b) => b.id === e.variant?.of)?.topic) === t).length;
  const topics = [...new Set([...Object.keys(TOPICS), ...bases.map((b) => b.topic ?? "")].filter((t) => bases.some((b) => b.topic === t)))];
  const shown = bases.filter((b) => !topic || b.topic === topic);
  const model = bases[0] ? modelName(bases[0].model) : undefined;

  const drop = async (e: React.DragEvent) => {
    e.preventDefault();
    setOver(false);
    const file = e.dataTransfer.files?.[0];
    if (!file) return;
    try {
      await openLocalTrace(file);
      navigate({ view: "run", trace: LOCAL });
    } catch (err) {
      setDropError(String((err as Error).message ?? err));
    }
  };

  return (
    <div className={over ? "dropping" : ""} onDragOver={(e) => { e.preventDefault(); setOver(true); }}
      onDragLeave={() => setOver(false)} onDrop={drop}>
      <TopBar here="home" model={model}>
        <div className="hero">
          <h1>Look inside an AI app, one real run at a time</h1>
          <p>Every number on this site comes from {model ? `IBM ${model}` : "a small open model"}, recorded step by step: what the app sent, what the model guessed, and what happened inside it.</p>
        </div>
      </TopBar>

      <main className="pad page"><div className="wrap home">
        <section className="doors" aria-label="Three ways in">
          <Link to={{ view: "story" }} className="door">
            <small>Story · {STEP_IDS.length} steps</small>
            <b>What does the app do around the model?</b>
            <span>One conversation, start to finish. Read it once; the runs assume you know it.</span>
            <span className="pills">{CHAPTERS.filter((c) => c.steps.length > 1).map((c, i) => <i key={c.id}>{i + 1} {c.title}</i>)}</span>
            <em>Start the story →</em>
          </Link>
          <Link to={{ view: "home", anchor: "runs" }} className="door">
            <small>Runs · {index?.length ?? "…"} recorded</small>
            <b>What happened in a real run?</b>
            <span>Every step an agent took: tools, MCP messages, memory, and what the app cut when the chat grew too long. Each run says what to notice.</span>
            <em>Browse the runs ↓</em>
          </Link>
          <a href={FORWARD_PASS} className="door">
            <small>Forward pass · runs in your browser</small>
            <b>What happens inside the model?</b>
            <span>Type a sentence and follow it through the model’s blocks: embedding, attention heads, MLP, probabilities.</span>
            <span className="aside">For a recorded answer, open a run and pick “Inside the model” on a model call.</span>
            <em>Open the forward pass →</em>
          </a>
        </section>

        <section id="runs" aria-labelledby="runs-h">
          <div className="sechead">
            <h2 id="runs-h">Recorded runs</h2>
            <OpenTraceButton />
          </div>
          <div className="seg chips" role="group" aria-label="Topic">
            <button aria-pressed={topic === null} onClick={() => setTopic(null)}>All · {count(null)}</button>
            {topics.map((t) => (
              <button key={t} aria-pressed={topic === t} onClick={() => setTopic(t)}>{topicOf(t).label} · {count(t)}</button>
            ))}
          </div>
          <p className="note">Each run is one recording with no randomness: it shows what happened once, not how often. A “what if” is the same run with one thing changed.</p>
          {error && <p role="alert">{error}</p>}
          {dropError && <p role="alert">{dropError}</p>}
          <div className="cards">
            {shown.map((b) => (
              <article key={b.id} className="card">
                <div className="tags">
                  <span className="tag" style={{ background: topicOf(b.topic).color }}>{topicOf(b.topic).label}</span>
                  {b.fidelity === 2 && <span className="tag soft">Has model internals</span>}
                  <small>{runFacts(b)}</small>
                </div>
                <h3>{b.title}</h3>
                {b.notice && <p><b>Notice:</b> {b.notice}</p>}
                <div className="cardlinks">
                  <Link to={{ view: "run", trace: b.path }} className="open">Open run →</Link>
                  {variantsOf(b.id).length > 0 && <small>What if:</small>}
                  {variantsOf(b.id).map((v) => (
                    <Link key={v.id} to={{ view: "run", trace: v.path }} className="whatif-chip" title={v.variant!.change}>{v.variant!.key.replace(/-/g, " ")}</Link>
                  ))}
                </div>
              </article>
            ))}
          </div>
        </section>

        <section className="own" aria-labelledby="own-h">
          <h2 id="own-h">Make your own run</h2>
          <ol>
            <li>
              <b>1. Describe the app</b>
              <span>A scenario file: the hidden instructions, the tools, the context budget, and what the user says.</span>
              <code>pipeline/scenarios/my-run.json</code>
            </li>
            <li>
              <b>2. Record it</b>
              <span>Runs the model on your machine and writes every step to one file. A few minutes on a CPU.</span>
              <code>python -m glassbox.record scenarios/my-run.json --out my-run.json</code>
            </li>
            <li>
              <b>3. Open it here</b>
              <span>Drop the file anywhere on this page. It is read in your browser and never uploaded.</span>
              <OpenTraceButton />
            </li>
          </ol>
        </section>

        <section className="next">
          <h2>Topics to come</h2>
          <span>Retrieval (RAG) · MCP resources and prompts · parallel tool calls and errors · prompt caching · sub-agents · real Claude Code sessions</span>
        </section>
      </div></main>
    </div>
  );
}
