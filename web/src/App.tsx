import { useCallback, useEffect, useMemo, useState } from "react";
import type { Trace } from "./trace/schema.gen";
import { scenes, type TokenizerCompare } from "./scenes";
import { ModeContext } from "./mode";
import { SUPPORTED } from "./trace/load";
import { BASE, href } from "./route";
import { Link, TopBar } from "./shell/TopBar";
import { CHAPTERS, chapterOf, RUN_LINKS, STEP_IDS } from "./story/chapters";
import { modelName } from "./topics";

/** The level of detail is remembered on this device; Technical unless the reader chose Plain. */
const LEVEL_KEY = "glassbox.level";
function savedLevel(): boolean {
  try { return localStorage.getItem(LEVEL_KEY) !== "plain"; } catch { return true; }
}
function saveLevel(technical: boolean) {
  try { localStorage.setItem(LEVEL_KEY, technical ? "technical" : "plain"); } catch { /* private mode: not remembered */ }
}

const TRACE_URL = `${BASE}traces/accra-umbrella.json`;
const TOKENIZERS_URL = `${BASE}traces/extras/tokenizer-compare.json`;

type Loaded = { trace: Trace; tokenizers: TokenizerCompare };

async function load(): Promise<Loaded> {
  const [t, k] = await Promise.all([fetch(TRACE_URL), fetch(TOKENIZERS_URL)]);
  if (!t.ok || !k.ok) throw new Error("Could not load the recorded run.");
  const trace = (await t.json()) as Trace;
  if (!SUPPORTED.includes(trace.schema ?? "")) throw new Error(`Unsupported trace format: ${trace.schema}`);
  return { trace, tokenizers: (await k.json()) as TokenizerCompare };
}

export default function App() {
  const [data, setData] = useState<Loaded | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [hood, setHoodState] = useState(savedLevel);
  const setHood = (technical: boolean) => { setHoodState(technical); saveLevel(technical); };
  // steps in chapter order (the scene list is keyed by id)
  const list = useMemo(() => {
    const all = data ? scenes(data.trace) : [];
    return STEP_IDS.map((id) => all.find((s) => s.id === id)).filter((s) => s !== undefined);
  }, [data]);
  const fromHash = useCallback(() => Math.max(0, list.findIndex((s) => `#${s.id}` === location.hash)), [list]);
  const [cur, setCur] = useState(0);

  useEffect(() => { load().then(setData, (e) => setError(String(e.message ?? e))); }, []);
  useEffect(() => { if (list.length) setCur(fromHash()); }, [list, fromHash]);
  useEffect(() => {
    const onHash = () => setCur(fromHash());
    addEventListener("hashchange", onHash);
    return () => removeEventListener("hashchange", onHash);
  }, [fromHash]);

  const go = useCallback((i: number) => {
    const k = Math.max(0, Math.min(list.length - 1, i));
    setCur(k);
    if (list[k]) history.replaceState(null, "", href({ view: "story", step: list[k].id }));
  }, [list]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement).closest("input,textarea,select")) return;
      if (e.key === "ArrowRight") go(cur + 1);
      if (e.key === "ArrowLeft") go(cur - 1);
    };
    addEventListener("keydown", onKey);
    return () => removeEventListener("keydown", onKey);
  }, [cur, go]);

  const S = list[cur];
  const chapter = S ? chapterOf(S.id) : CHAPTERS[0];
  const indexOf = (id: string) => list.findIndex((s) => s.id === id);
  const links = S ? RUN_LINKS[S.id] ?? [] : [];
  return (
    <ModeContext.Provider value={{ hood }}>
      <div className={hood ? "hood" : ""}>
        <TopBar here="story" model={data ? modelName(data.trace.model.id) : undefined}>
          <div className="storybar">
            <div className="chapters" role="tablist" aria-label="Chapters">
              {CHAPTERS.map((c, i) => (
                <button key={c.id} role="tab" aria-selected={c === chapter} onClick={() => go(indexOf(c.steps[0]))}>
                  {c.steps.length > 1 ? <>{i + 1} {c.title} <small>· {c.steps.length}</small></> : c.title}
                </button>
              ))}
            </div>
            <div className="mode" role="group" aria-label="Level of detail">
              <button aria-pressed={!hood} onClick={() => setHood(false)}>Plain</button>
              <button aria-pressed={hood} onClick={() => setHood(true)}>Technical</button>
            </div>
          </div>
        </TopBar>

        <div className="pad"><div className="wrap">
          <nav className="steps" aria-label="Steps in this chapter">
            {chapter.steps.map((id) => {
              const s = list[indexOf(id)];
              return s && <button key={id} aria-current={indexOf(id) === cur ? "step" : undefined} onClick={() => go(indexOf(id))}>{s.nav}</button>;
            })}
            {S && <span>Step {cur + 1} of {list.length}</span>}
          </nav>
        </div></div>

        <main className="pad wrap">
          <section className="cap">
            {error ? (
              <><h2>Could not load the recorded run</h2><p className="lead">{error} Reload the page to try again.</p></>
            ) : !S ? (
              <h2>Loading the recorded run…</h2>
            ) : (
              <>
                <h2>{S.title}</h2>
                <p className="lead only-simple">{S.simple}</p>
                <p className="lead only-hood">{S.hood}</p>
                {S.more && <details><summary>Explain more</summary><p>{S.more}</p></details>}
                {S.dyk && <div className="dyk"><b>{S.dyk[0]}</b>{S.dyk[1]}</div>}
                {links.length > 0 && (
                  <div className="dyk runlinks">
                    <b>See it in a real run</b>
                    {links.map((l) => <Link key={l.label} to={{ view: "run", trace: l.trace, event: l.event }}>{l.label} →</Link>)}
                  </div>
                )}
                <div className="pager">
                  <button className="btn" disabled={cur === 0} onClick={() => go(cur - 1)}>Back</button>
                  <button className="btn pri" disabled={cur === list.length - 1} onClick={() => go(cur + 1)}>Next</button>
                </div>
              </>
            )}
          </section>
          <section className="vis">{S && data && <S.View key={S.id} trace={data.trace} extras={{ tokenizers: data.tokenizers }} />}</section>
        </main>

        <footer className="pad">
          <div className="wrap">
            {data && (
              <>
                <p><b>Where the numbers come from.</b> Tokens, probabilities and replies are from a real run of {data.trace.model.id}, a small open model{data.trace.model.parameters ? ` with ${(data.trace.model.parameters / 1e9).toFixed(1)} billion parameters` : ""}, on this exact conversation. Claude and ChatGPT are much larger, but the machinery around them works the same way.</p>
                {data.trace.provenance.notes?.map((n) => <p key={n}>{n}</p>)}
                {data.tokenizers.placeholder && <p>The Twi sentence is a placeholder until a Twi speaker checks it.</p>}
              </>
            )}
          </div>
        </footer>
      </div>
    </ModeContext.Provider>
  );
}
