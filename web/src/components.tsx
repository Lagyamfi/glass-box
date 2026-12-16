import { useEffect, useRef, useState, type ReactNode } from "react";
import type { Alternative, ModelCall, Step, Token } from "./trace/schema.gen";
import {
  SEGMENTS,
  groupTokens,
  pct,
  prob,
  segmentCounts,
  showToken,
  type ChatItem,
  type Segment,
} from "./trace/derive";
import { useMode } from "./mode";

export const LABEL: Record<Segment, string> = {
  system: "Hidden instructions",
  tools: "Tool menu",
  user: "Your message",
  assistant: "Ama's earlier reply",
  tool_call: "Model's tool request",
  tool_result: "Tool result",
  memory: "Saved memories (added by the app)",
  summary: "Summary (added by the app)",
  frame: "Format markers",
};
export const HOOD_LABEL: Record<Segment, string> = {
  system: "system prompt",
  tools: "tool definitions",
  user: "user turn",
  assistant: "assistant turn",
  tool_call: "tool call",
  tool_result: "tool response",
  memory: "injected memories",
  summary: "compaction summary",
  frame: "chat-template markers",
};
const segVar = (s: Segment) => ({ "--c": `var(--c-${s})` }) as React.CSSProperties;

export function Panel({ title, note, children, className }: { title?: ReactNode; note?: ReactNode; children: ReactNode; className?: string }) {
  return (
    <div className={`panel ${className ?? ""}`}>
      {title && (
        <div className="ptitle">
          <h3>{title}</h3>
          {note && <small>{note}</small>}
        </div>
      )}
      {children}
    </div>
  );
}

export function Phone({ items }: { items: ChatItem[] }) {
  return (
    <div className="phone">
      <div className="ph-bar"><i>A</i>Ama</div>
      <div className="ph-body">
        {items.map((it, i) =>
          it.kind === "note" ? <div key={i} className="toolnote">{it.text}</div>
            : <div key={i} className={`bub ${it.kind === "user" ? "u" : "a"}`}>{it.text}</div>)}
      </div>
      <div className="ph-in">Message Ama…</div>
    </div>
  );
}

export function Legend({ call }: { call: ModelCall }) {
  const { hood } = useMode();
  const counts = segmentCounts(call);
  return (
    <div className="legend">
      {SEGMENTS.filter((s) => counts[s]).map((s) => (
        <span key={s}><i style={{ background: `var(--c-${s})` }} />{hood ? HOOD_LABEL[s] : LABEL[s]} · {counts[s]}</span>
      ))}
    </div>
  );
}

/** The document the model reads: plain blocks in Simple mode, exact text in Under-the-hood mode. */
export function DocView({ call, from = 0, toolSummary }: { call: ModelCall; from?: number; toolSummary: string }) {
  const { hood } = useMode();
  const groups = groupTokens(call.input.tokens ?? [], from);
  if (hood)
    return (
      <pre className="raw">
        {groups.map((g, i) => <span key={i} className={g.segment === "frame" ? "frame" : ""} style={segVar(g.segment)}>{g.text}</span>)}
      </pre>
    );
  const tools = segmentCounts(call).tools;
  return (
    <>
      {groups.map((g, i) => {
        if (g.segment === "frame") {
          const roles = [...g.text.matchAll(/<\|im_start\|>(\w+)|<\|start_of_role\|>(\w+)<\|end_of_role\|>/g)].map((m) => m[1] ?? m[2]);
          return roles.map((r, k) => (
            <div key={`${i}-${k}`} className="role">start of {r === "assistant" ? "Ama" : r === "system" ? "instructions" : "user"} part</div>
          ));
        }
        let text = g.text.trim();
        if (g.segment === "tools") text = `${toolSummary}\n+ instructions on exactly how to ask for it (${tools} tokens of text)`;
        if (g.segment === "tool_result") text = text.replace(/<\/?tool_response>/g, "").trim();
        return (
          <div key={i} className="blk" style={segVar(g.segment)}>
            <h4>{LABEL[g.segment]}</h4>
            <p>{text}</p>
          </div>
        );
      })}
    </>
  );
}

export function TokenChips({ tokens, from = 0, ids = false }: { tokens: Token[]; from?: number; ids?: boolean }) {
  const { hood } = useMode();
  return (
    <div className="chips">
      {tokens.slice(from).map((t, i) => (
        <Chip key={i} token={t} alt={i % 2 === 1} dots={hood} id={ids && hood ? t.id : undefined} />
      ))}
    </div>
  );
}

function Chip({ token, alt, dots, id, sel, onClick, fresh }: {
  token: Token; alt?: boolean; dots?: boolean; id?: number | null; sel?: boolean; onClick?: () => void; fresh?: boolean;
}) {
  return (
    <>
      <span
        className={`chip${alt ? " alt" : ""}${sel ? " sel" : ""}${fresh ? " new" : ""}`}
        style={{ ...segVar(token.segment), cursor: onClick ? "pointer" : undefined }}
        title={token.id != null ? `token #${token.id}` : undefined}
        onClick={onClick}
      >
        {showToken(token.text, dots)}
        {id != null && <sub>{id}</sub>}
      </span>
      {token.text.includes("\n") && <br />}
    </>
  );
}

export function ProbBars({ cands, winner, n = 8 }: { cands: { text: string; p: number }[]; winner?: string | null; n?: number }) {
  return (
    <div className="bars">
      {cands.slice(0, n).map((c, i) => (
        <div key={i} className={c.text === winner ? "win" : ""}>
          <span className="tk">{showToken(c.text)}</span>
          <span className="tr"><div style={{ width: `${(c.p * 100).toFixed(1)}%` }} /></span>
          <span className="pv">{pct(c.p)}</span>
        </div>
      ))}
    </div>
  );
}

export const altsAsProbs = (alts: Alternative[]) => alts.map((a) => ({ text: a.text, p: prob(a.logprob) }));

export function Json({ value }: { value: unknown }) {
  return <div className="scrollbox"><pre>{JSON.stringify(value, null, 2)}</pre></div>;
}

export function Stat({ value, label, color }: { value: ReactNode; label: string; color?: string }) {
  return (
    <div className="stat" style={color ? ({ "--c": color } as React.CSSProperties) : undefined}>
      <b>{value}</b><span>{label}</span>
    </div>
  );
}

/** Replays one recorded model call token by token, with the candidates at every step. */
export function Generator({ call, contextFrom }: { call: ModelCall; contextFrom?: number }) {
  const { hood } = useMode();
  const steps: Step[] = call.output.steps ?? [];
  const [i, setI] = useState(0);
  const [sel, setSel] = useState(0);
  const [playing, setPlaying] = useState(false);
  const tapeRef = useRef<HTMLDivElement>(null);
  const tokens = call.input.tokens ?? [];
  const ctxFrom = contextFrom ?? Math.max(0, tokens.length - 12);

  useEffect(() => {
    if (!playing) return;
    const t = setInterval(() => {
      setI((v) => {
        if (v >= steps.length) { setPlaying(false); return v; }
        setSel(v);
        return v + 1;
      });
    }, 260);
    return () => clearInterval(t);
  }, [playing, steps.length]);

  useEffect(() => {
    const el = tapeRef.current?.parentElement;
    if (el) el.scrollTop = el.scrollHeight;
  }, [i]);

  const step = () => { setPlaying(false); if (i < steps.length) { setSel(i); setI(i + 1); } };
  const s = steps[sel];
  return (
    <>
      <Panel title="The document, growing" note={`${i} of ${steps.length} tokens written`}>
        <div className="ctrl" style={{ marginBottom: 10 }}>
          <button className="btn pri" onClick={() => { if (i >= steps.length) setI(0); setPlaying((p) => !p); }}>{playing ? "Pause" : "Play"}</button>
          <button className="btn" onClick={step}>One token</button>
          <button className="btn" onClick={() => { setPlaying(false); setI(0); setSel(0); }}>Reset</button>
        </div>
        <div className="scrollbox" style={{ maxHeight: 260 }}>
          <div className="chips" ref={tapeRef}>
            <span style={{ opacity: 0.55 }}>…</span>
            {tokens.slice(ctxFrom).map((t, k) => <Chip key={`c${k}`} token={t} alt={k % 2 === 1} dots={hood} />)}
            {steps.slice(0, i).map((st, k) => (
              <Chip key={`s${k}`} token={{ ...st.token, segment: "assistant" }} dots={hood} sel={k === sel} fresh={k === i - 1} onClick={() => setSel(k)} />
            ))}
          </div>
        </div>
      </Panel>
      <Panel title={i ? `Step ${sel + 1}: guesses for the next token` : "The model's guesses for each step"} note="tap any pink token">
        {i === 0 || !s ? (
          <p className="note">Press Play. Each step runs the whole model once and adds one token.</p>
        ) : (
          <>
            <ProbBars cands={altsAsProbs(s.top ?? [])} winner={s.token.text} />
            <p className="note">
              Picked: “{showToken(s.token.text)}” at {pct(prob(s.logprob ?? 0))}. {hood ? "Greedy decoding: always the top candidate." : "This run always took the favourite."}
            </p>
          </>
        )}
      </Panel>
    </>
  );
}
