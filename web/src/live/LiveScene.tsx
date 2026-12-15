/* "Your turn": run a small model in the visitor's browser and show its internals live. */
import { useEffect, useRef, useState } from "react";
import { Panel, ProbBars } from "../components";
import { ForwardPassLink, LayerTower } from "../inside";
import { fmt, pct, prob, showToken } from "../trace/derive";
import type { LiveResult, WebModelMeta } from "./format";

export const WEB_MODEL_URL: string =
  import.meta.env.VITE_GLASSBOX_WEB_MODEL ?? "https://huggingface.co/Ghana-NLP/granite-4.0-1b-glassbox/resolve/main";

type Phase =
  | { kind: "idle" }
  | { kind: "loading"; loaded: number; total: number }
  | { kind: "ready"; meta: WebModelMeta; backend: string }
  | { kind: "error"; message: string };

const DEFAULT_TEXT = "Will it rain in Accra tomorrow? I think I should carry an";

export function LiveScene() {
  const worker = useRef<Worker | null>(null);
  const pending = useRef(new Map<number, (r: LiveResult) => void>());
  const nextId = useRef(1);
  const [phase, setPhase] = useState<Phase>({ kind: "idle" });
  const [text, setText] = useState(DEFAULT_TEXT);
  const [result, setResult] = useState<LiveResult | null>(null);
  const [busy, setBusy] = useState(false);
  const [layer, setLayer] = useState<number | null>(null);

  useEffect(() => () => worker.current?.terminate(), []);

  const start = () => {
    const w = new Worker(new URL("./engine.worker.ts", import.meta.url), { type: "module" });
    worker.current = w;
    w.onmessage = (e: MessageEvent) => {
      const m = e.data;
      if (m.type === "progress") setPhase({ kind: "loading", loaded: m.loaded, total: m.total });
      else if (m.type === "ready") { setPhase({ kind: "ready", meta: m.meta, backend: m.backend }); run(DEFAULT_TEXT); }
      else if (m.type === "result") { pending.current.get(m.id)?.(m.result); pending.current.delete(m.id); }
      else if (m.type === "error") { setBusy(false); setPhase((p) => (p.kind === "ready" ? p : { kind: "error", message: m.message })); }
    };
    setPhase({ kind: "loading", loaded: 0, total: 0 });
    w.postMessage({ type: "load", base: WEB_MODEL_URL });
  };

  const run = (t: string) => {
    if (!worker.current) return;
    const id = nextId.current++;
    setBusy(true);
    pending.current.set(id, (r) => { setResult(r); setBusy(false); });
    worker.current.postMessage({ type: "run", id, text: t });
  };

  if (phase.kind === "idle" || phase.kind === "error") {
    return (
      <Panel title="Run a real model on your own computer">
        <p style={{ marginTop: 0 }}>
          This downloads IBM’s Granite 4.0 1B, a small open model (about 1.2 GB, compressed to 4 bits), and runs it inside
          this page. Nothing you type leaves your browser. Works best on a laptop or desktop with a recent browser.
        </p>
        {phase.kind === "error" && <p className="note" style={{ color: "var(--acc)" }}>Could not start: {phase.message}</p>}
        <button className="btn pri" onClick={start}>Load the model</button>
      </Panel>
    );
  }
  if (phase.kind === "loading") {
    const f = phase.total ? phase.loaded / phase.total : 0;
    return (
      <Panel title="Loading the model" note={phase.total ? `${fmt(Math.round(phase.loaded / 1e6))} of ${fmt(Math.round(phase.total / 1e6))} MB` : "starting"}>
        <div className="sbar" style={{ background: "var(--bg)" }}><div style={{ width: `${(f * 100).toFixed(1)}%`, background: "var(--acc)" }} /></div>
        <p className="note">The first time takes a while; your browser keeps it afterwards.</p>
      </Panel>
    );
  }

  const top = result?.final[0];
  const L = result ? result.attention.length : 0;
  const att = result ? (layer === null ? meanRows(result.attention) : result.attention[layer - 1]) : [];
  const maxAtt = Math.max(1e-9, ...att.slice(1));
  return (
    <>
      <Panel title="Type anything" note={`Granite 4.0 1B · ${phase.backend === "webgpu" ? "on your graphics chip" : "on your processor"}${result?.ms ? ` · ${Math.round(result.ms)} ms` : ""}`}>
        <form className="ctrl" onSubmit={(e) => { e.preventDefault(); run(text); }}>
          <input id="live-text" className="live-input" value={text} onChange={(e) => setText(e.target.value)} maxLength={400} />
          <button className="btn pri" disabled={busy}>{busy ? "Thinking…" : "Run"}</button>
          {top && <button type="button" className="btn" disabled={busy} onClick={() => { const t = text + top[0]; setText(t); run(t); }}>Add “{showToken(top[0]).trim() || "␣"}”</button>}
        </form>
      </Panel>
      {result && top && (
        <>
          <Panel title="Its guesses for the next token" note={`top pick ${pct(prob(top[1]))}`}>
            <ProbBars cands={result.final.map(([t, lp]) => ({ text: t, p: prob(lp) }))} winner={top[0]} n={8} />
          </Panel>
          <Panel title={`How “${showToken(top[0]).trim()}” formed, layer by layer`} note="bottom = input, top = output">
            <LayerTower lens={result.lens} />
          </Panel>
          <Panel title="Where the last token looked" note={layer === null ? "average of all layers" : `layer ${layer}`}>
            <div className="ctrl" style={{ marginBottom: 8 }}>
              <label htmlFor="live-layer">Layer <span className="mono">{layer ?? "all"}</span></label>
              <input id="live-layer" type="range" min={0} max={L} value={layer ?? 0} onChange={(e) => setLayer(+e.target.value || null)} />
            </div>
            <div className="heatdoc">
              {result.tokens.map((t, i) => (
                <span key={i} className={i > 0 && att[i] > 0 ? "hot" : ""} style={{ "--w": Math.min(1, Math.sqrt((att[i] ?? 0) / maxAtt)) } as React.CSSProperties}>{t.text}</span>
              ))}
            </div>
            <p className="note">The first token is skipped: models park spare attention there.</p>
            <ForwardPassLink text={text} from="your-turn" />
          </Panel>
        </>
      )}
    </>
  );
}

function meanRows(rows: number[][]): number[] {
  const out = new Array<number>(rows[0]?.length ?? 0).fill(0);
  for (const r of rows) r.forEach((v, i) => (out[i] += v / rows.length));
  return out;
}
