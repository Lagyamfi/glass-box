import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { Trace } from "./trace/schema.gen";
import { scenes, type TokenizerCompare } from "./scenes";
import { ModeContext } from "./mode";
import { SUPPORTED } from "./trace/load";

const BASE = import.meta.env.BASE_URL;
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
  const [hood, setHood] = useState(false);
  const list = useMemo(() => (data ? scenes(data.trace) : []), [data]);
  const fromHash = useCallback(() => Math.max(0, list.findIndex((s) => `#${s.id}` === location.hash)), [list]);
  const [cur, setCur] = useState(0);
  const navRef = useRef<HTMLElement>(null);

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
    if (list[k]) history.replaceState(null, "", `#${list[k].id}`);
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

  useEffect(() => {
    const nav = navRef.current, b = nav?.children[cur] as HTMLElement | undefined;
    if (nav && b) nav.scrollTo({ left: b.offsetLeft - nav.offsetLeft - 16, behavior: "smooth" });
  }, [cur]);

  const S = list[cur];
  return (
    <ModeContext.Provider value={{ hood }}>
      <div className={hood ? "hood" : ""}>
        <header className="pad">
          <div className="wrap">
            <div className="hrow">
              <div>
                <h1>Glass Box</h1>
                <p>What really happens when you chat with an AI assistant, shown with one real conversation.</p>
              </div>
              <div className="hlinks">
                <a className="ex-back" href={`${BASE}?view=explore`}>Trace explorer</a>
                <div className="mode" role="group" aria-label="Level of detail">
                  <button aria-pressed={!hood} onClick={() => setHood(false)}>Simple</button>
                  <button aria-pressed={hood} onClick={() => setHood(true)}>Under the hood</button>
                </div>
              </div>
            </div>
            <nav ref={navRef} aria-label="Scenes">
              {list.map((s, i) => (
                <button key={s.id} aria-current={i === cur ? "step" : undefined} onClick={() => go(i)}>{s.nav}</button>
              ))}
            </nav>
          </div>
        </header>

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
                <div className="pager">
                  <span>{cur + 1} of {list.length}</span>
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
