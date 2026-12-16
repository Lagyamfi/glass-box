/* Inside the model: layer-by-layer guesses, where it looked, and what-if variants. */
import { useMemo, useState } from "react";
import type { ModelCall, Trace } from "./trace/schema.gen";
import type { Ablation, CallInternals, Internals } from "./trace/internals.gen";
import { callsOfTurn, modelCalls, pct, prob, showToken, toolCallsOf, toolResultOf } from "./trace/derive";
import { loadInternals, loadVariants, useAsync } from "./trace/load";
import { Panel, ProbBars, altsAsProbs } from "./components";
import { useMode } from "./mode";

/* ---- shared pieces --------------------------------------------------------------------------- */

interface Pick { call: ModelCall; ci: CallInternals; step: number }

function useInternals(trace: Trace) {
  return useAsync(() => loadInternals(trace), [trace.id]);
}

function Loading({ error }: { error?: string }) {
  return <Panel><p className="note" style={{ margin: 0 }}>{error ? `Could not load the model internals: ${error}` : "Loading what happened inside the model…"}</p></Panel>;
}

/** The calls worth exploring, with friendly names. */
function namedCalls(trace: Trace) {
  const out: { name: string; call: ModelCall }[] = [];
  for (const turn of [1, 2]) {
    const { toolRequest, answer } = callsOfTurn(trace, turn);
    const city = toolRequest ? String(toolCallsOf(trace, toolRequest.id)[0]?.arguments.city ?? "") : "";
    if (answer) out.push({ name: `Answer${city ? ` about ${city}` : ""}`, call: answer });
    if (toolRequest) out.push({ name: `Tool request${city ? ` (${city})` : ""}`, call: toolRequest });
  }
  return out;
}

const ablationFor = (ins: Internals, callId: string, step: number) =>
  ins.ablations?.find((a) => a.model_call_id === callId && a.step === step);

/** Answer tokens as chips to choose a step; tokens with a leave-one-out test get a dot. */
function StepPicker({ trace, ins, value, onChange, preferTested }: {
  trace: Trace; ins: Internals; value: Pick; onChange: (p: Pick) => void; preferTested?: boolean;
}) {
  const calls = namedCalls(trace).filter((c) => ins.calls.some((ci) => ci.model_call_id === c.call.id));
  const choose = (call: ModelCall) => {
    const ci = ins.calls.find((x) => x.model_call_id === call.id)!;
    const tested = ins.ablations?.filter((a) => a.model_call_id === call.id).map((a) => a.step) ?? [];
    onChange({ call, ci, step: preferTested && tested.length ? tested[tested.length - 1] : 0 });
  };
  const steps = value.call.output.steps ?? [];
  return (
    <>
      <div className="ctrl" style={{ marginBottom: 10 }}>
        <span className="seg">
          {calls.map((c) => <button key={c.call.id} aria-pressed={c.call.id === value.call.id} onClick={() => choose(c.call)}>{c.name}</button>)}
        </span>
      </div>
      <div className="chips pick">
        {steps.map((s, k) => {
          if (s.token.text.startsWith("<|")) return null;
          const tested = !!ablationFor(ins, value.call.id, k);
          return (
            <span key={k} className={`chip${k === value.step ? " sel" : ""}${tested ? " tested" : ""}`}
              style={{ "--c": "var(--c-assistant)", cursor: "pointer" } as React.CSSProperties}
              onClick={() => onChange({ ...value, step: k })} title={tested ? "leave-one-out tested" : undefined}>
              {showToken(s.token.text)}
            </span>
          );
        })}
      </div>
    </>
  );
}

function initialPick(trace: Trace, ins: Internals, preferTested: boolean): Pick | null {
  const first = namedCalls(trace).find((c) => ins.calls.some((ci) => ci.model_call_id === c.call.id));
  if (!first) return null;
  const ci = ins.calls.find((x) => x.model_call_id === first.call.id)!;
  const tested = ins.ablations?.filter((a) => a.model_call_id === first.call.id).map((a) => a.step) ?? [];
  return { call: first.call, ci, step: preferTested && tested.length ? tested[tested.length - 1] : 0 };
}

/** Opens the Transformer Explainer fork with this text, to see one full pass through a (smaller) model. */
export function ForwardPassLink({ text, from }: { text: string; from: string }) {
  // Transformer Explainer's diagram is designed for up to 12 words; send the last 12.
  const words = text.trim().split(/\s+/).filter(Boolean);
  if (!words.length) return null;
  const href = `${import.meta.env.BASE_URL}forward-pass/?text=${encodeURIComponent(words.slice(-12).join(" "))}&from=${from}`;
  return (
    <p className="note" style={{ marginTop: 12 }}>
      <a className="btn" href={href}>See every step of the forward pass →</a>{" "}
      Runs the same model in your browser on the last 12 words, without the app’s instructions, so its numbers will differ from this recording.
    </p>
  );
}

/* ---- layer by layer --------------------------------------------------------------------------- */

/** Layer from which the top guess stays equal to the final answer. */
export function settleLayer(lens: [string, number][][]): number {
  const final = lens[lens.length - 1][0][0];
  let k = lens.length - 1;
  while (k > 0 && lens[k - 1][0][0] === final) k--;
  return k;
}

/** The readable top guesses on the way up, without repeats: e.g. There → Yes → According. */
export function guessPath(lens: [string, number][][], minP = 0.05): string[] {
  const out: string[] = [];
  for (const layer of lens) {
    const [text, lp] = layer[0];
    if (prob(lp) < minP || !text.trim()) continue;
    if (out[out.length - 1] !== text) out.push(text);
  }
  return out;
}

/** The layer-by-layer guesses for one token, drawn bottom (input) to top (output). Shared by recorded and live views. */
export function LayerTower({ lens, settle, only }: { lens: [string, number][][]; settle?: number; only?: number[] }) {
  const L = lens.length - 1;
  const from = settle ?? settleLayer(lens);
  return (
    <div className="tower">
      {lens.map((_, i) => {
        const layer = L - i;
        if (only && !only.includes(layer)) return null;
        const guesses = lens[layer];
        const [text, lp] = guesses[0];
        const faint = prob(lp) < 0.05;
        return (
          <div key={layer} className={`floor${layer >= from ? " settled" : ""}${faint ? " faint" : ""}`} style={{ animationDelay: `${(L - layer) * 22}ms` }}>
            <span className="lvl">{layer === 0 ? "input" : layer === L ? `layer ${layer} · output` : `layer ${layer}`}</span>
            <span className="tk">{showToken(text)}</span>
            <span className="tr"><div style={{ width: `${(prob(lp) * 100).toFixed(1)}%` }} /></span>
            <span className="pv">{pct(prob(lp))}</span>
            <span className="alts">{guesses.slice(1).map(([t]) => showToken(t)).join("  ")}</span>
          </div>
        );
      })}
    </div>
  );
}

export function LayerScene({ trace }: { trace: Trace }) {
  const { data: ins, error } = useInternals(trace);
  const [pick, setPick] = useState<Pick | null>(null);
  const p = pick ?? (ins ? initialPick(trace, ins, false) : null);
  if (!ins || !p) return <Loading error={error} />;
  const st = p.ci.steps[p.step];
  const L = st.lens.length - 1;
  const settle = settleLayer(st.lens);
  const path = guessPath(st.lens);
  const chosen = p.call.output.steps![p.step].token.text;
  return (
    <>
      <Panel title="Pick a token Ama wrote" note="then watch it form, layer by layer">
        <StepPicker trace={trace} ins={ins} value={p} onChange={setPick} />
      </Panel>
      <Panel title={`“${showToken(chosen)}”: settles at layer ${settle} of ${L}`} note={path.length > 1 ? `its guess moved: ${path.map((x) => showToken(x)).join(" → ")}` : "one guess all the way up"}>
        <LayerTower lens={st.lens} settle={settle} key={`${p.call.id}-${p.step}`} />
        <p className="note">Read from the bottom up. Each layer refines a running guess; faded rows are layers where the guess is still noise.</p>
        <ForwardPassLink text={(p.call.output.steps ?? []).slice(0, p.step).map((s) => s.token.text).join("")} from="layer-by-layer" />
      </Panel>
    </>
  );
}

/** The layers worth showing first: the output, and each layer where the top guess differs from the layer above. */
export function changeLayers(lens: [string, number][][]): number[] {
  const L = lens.length - 1;
  return lens.map((_, k) => k).filter((k) => k === L || lens[k][0][0] !== lens[k + 1][0][0]);
}

/* ---- where it looked ------------------------------------------------------------------------- */

type Heat = Map<number, number>; // position → weight in [0, 1]

function attentionHeat(ci: CallInternals, step: number, layer: number | null): Heat {
  const st = ci.steps[step];
  const src = layer === null ? st.attention_mean : st.attention[layer - 1];
  const max = Math.max(...src.map(([, w]) => w), 1e-9);
  return new Map(src.map(([pos, w]) => [pos, w / max]));
}

interface Effect { start: number; end: number; text: string; segment: string; delta: number; without: number }

function effects(ab: Ablation): Effect[] {
  const base = prob(ab.logprob);
  return ab.effects.map((e) => ({ ...e, without: prob(e.logprob), delta: base - prob(e.logprob) }));
}

function ablationHeat(ab: Ablation): Heat {
  const es = effects(ab);
  const max = Math.max(...es.map((e) => Math.abs(e.delta)), 1e-9);
  const heat: Heat = new Map();
  for (const e of es) for (let k = e.start; k < e.end; k++) heat.set(k, e.delta / max);
  return heat;
}

function HeatDoc({ trace, call, ci, step, heat }: { trace: Trace; call: ModelCall; ci: CallInternals; step: number; heat: Heat }) {
  const { hood } = useMode();
  const toks = call.input.tokens ?? [];
  const written = (call.output.steps ?? []).slice(0, step);
  const all = [...toks.map((t) => ({ text: t.text, seg: t.segment })), ...written.map((s) => ({ text: s.token.text, seg: "assistant" as const }))];
  // In Simple mode, fold the long tool menu away unless something in it is hot.
  const toolSpan = toks.reduce<[number, number] | null>((acc, t, i) => (t.segment === "tools" ? [acc ? acc[0] : i, i + 1] : acc), null);
  const toolHot = toolSpan && [...heat.entries()].some(([pos, w]) => pos >= toolSpan[0] && pos < toolSpan[1] && Math.abs(w) > 0.25);
  void trace; void ci;
  return (
    <div className="scrollbox heatdoc">
      {all.map((t, i) => {
        if (!hood && toolSpan && !toolHot && i >= toolSpan[0] && i < toolSpan[1]) {
          return i === toolSpan[0] ? <span key={i} className="fold">[tool menu: {toolSpan[1] - toolSpan[0]} tokens]</span> : null;
        }
        if (!hood && t.seg === "frame") return t.text.includes("\n") ? <br key={i} /> : null;
        const w = heat.get(i) ?? 0;
        const cls = w > 0 ? "hot" : w < 0 ? "cold" : "";
        return (
          <span key={i} className={`${cls}${i === toks.length + step - 1 ? " cur" : ""}${t.seg === "frame" ? " fr" : ""}`}
            style={w ? ({ "--w": Math.min(1, Math.sqrt(Math.abs(w))) } as React.CSSProperties) : undefined}>
            {t.text}
          </span>
        );
      })}
      <span className="next">▮</span>
    </div>
  );
}

export function LookedScene({ trace }: { trace: Trace }) {
  const { data: ins, error } = useInternals(trace);
  const [pick, setPick] = useState<Pick | null>(null);
  const [mode, setMode] = useState<"loo" | "attn">("loo");
  const [layer, setLayer] = useState<number | null>(null);
  const p = pick ?? (ins ? initialPick(trace, ins, true) : null);
  const ab = ins && p ? ablationFor(ins, p.call.id, p.step) : undefined;
  const top = useMemo(() => (ab ? effects(ab).sort((a, b) => Math.abs(b.delta) - Math.abs(a.delta)).slice(0, 6) : []), [ab]);
  if (!ins || !p) return <Loading error={error} />;
  const L = p.ci.steps[p.step].attention.length;
  const useLoo = mode === "loo" && !!ab;
  const heat = useLoo ? ablationHeat(ab!) : attentionHeat(p.ci, p.step, layer);
  const chosen = p.call.output.steps![p.step].token.text;
  return (
    <>
      <Panel title="Pick a token Ama wrote" note="dotted ones have the deeper test">
        <StepPicker trace={trace} ins={ins} value={p} onChange={setPick} preferTested />
      </Panel>
      <Panel title={`Writing “${showToken(chosen)}”`} note={`chosen at ${pct(prob(p.call.output.steps![p.step].logprob ?? 0))}`}>
        <div className="ctrl" style={{ marginBottom: 10 }}>
          <span className="seg">
            <button aria-pressed={useLoo} disabled={!ab} onClick={() => setMode("loo")}>What mattered</button>
            <button aria-pressed={!useLoo} onClick={() => setMode("attn")}>Where it looked</button>
          </span>
          {!useLoo && (
            <>
              <label htmlFor="w-l">Layer <span className="mono">{layer ?? "all"}</span></label>
              <input id="w-l" type="range" min={0} max={L} value={layer ?? 0} onChange={(e) => setLayer(+e.target.value || null)} />
            </>
          )}
        </div>
        {useLoo ? (
          <div className="bars loo">
            {top.map((e, i) => (
              <div key={i} className={e.delta > 0 ? "win" : ""}>
                <span className="tk">{e.text.trim() || "␣"}</span>
                <span className="tr"><div style={{ width: `${Math.min(100, Math.abs(e.delta) * 100).toFixed(1)}%`, background: e.delta > 0 ? "var(--acc)" : "var(--c-user)" }} /></span>
                <span className="pv">{pct(prob(ab!.logprob))} → {pct(e.without)}</span>
              </div>
            ))}
          </div>
        ) : null}
        <p className="note" style={{ marginTop: useLoo ? 10 : 0 }}>
          {useLoo
            ? `Each word was deleted in turn and the model re-run. Pink words made “${showToken(chosen).trim()}” more likely; blue words made it less likely. Bars show the change.`
            : !ab
              ? "The deeper word-by-word test was run for the dotted tokens only. Attention is available for every token."
              : "Highlighted: the places the model's attention went most while writing this token. Attention shows where information can flow, not proof of why."}
        </p>
        <HeatDoc trace={trace} call={p.call} ci={p.ci} step={p.step} heat={heat} />
      </Panel>
    </>
  );
}

/* ---- what if -------------------------------------------------------------------------------- */

function forecastOf(trace: Trace): Record<string, unknown> | undefined {
  const req = callsOfTurn(trace, 1).toolRequest;
  const tc = req && toolCallsOf(trace, req.id)[0];
  const tr = tc && toolResultOf(trace, tc.id);
  return tr?.content as Record<string, unknown> | undefined;
}

export function WhatIfScene({ trace }: { trace: Trace }) {
  const { data: variants, error } = useAsync(() => loadVariants(trace), [trace.id]);
  if (!variants) return <Loading error={error} />;
  const rain = (t: Trace) => parseFloat(String(forecastOf(t)?.chance_of_rain ?? "0"));
  const all = [trace, ...variants].sort((a, b) => rain(a) - rain(b));
  return (
    <div className="whatif">
      {all.map((t) => {
        const f = forecastOf(t) ?? {};
        const ans = callsOfTurn(t, 1).answer;
        const first = ans?.output.steps?.[0];
        return (
          <Panel key={t.id} className={t.variant ? "" : "orig"} title={`${String(f.chance_of_rain ?? "?")} chance of rain`} note={t.variant ? "what if" : "what really happened"}>
            <p className="cond">{String(f.condition ?? "")}</p>
            <div className="bub a" style={{ maxWidth: "100%" }}>{ans?.output.text}</div>
            {first && (
              <>
                <p className="note" style={{ margin: "12px 0 6px" }}>First word, top guesses</p>
                <ProbBars cands={altsAsProbs(first.top ?? [])} winner={first.token.text} n={4} />
              </>
            )}
          </Panel>
        );
      })}
    </div>
  );
}

export { modelCalls };

/* ---- one model call, for the run page --------------------------------------------------------- */

/** Inside one recorded model call: how a chosen token formed layer by layer, and what it relied on. */
export function InsideCall({ trace, call }: { trace: Trace; call: ModelCall }) {
  const { data: ins, error } = useInternals(trace);
  const ci = ins?.calls.find((c) => c.model_call_id === call.id);
  const tested = useMemo(() => ins?.ablations?.filter((a) => a.model_call_id === call.id).map((a) => a.step) ?? [], [ins, call.id]);
  const [picked, setPicked] = useState<number | null>(null);
  const [all, setAll] = useState(false);
  if (error || ins === undefined) return <Loading error={error} />;
  if (!ins || !ci) return <p className="note">Nothing was recorded inside the model for this call.</p>;
  const steps = call.output.steps ?? [];
  const step = Math.min(picked ?? (tested.length ? tested[tested.length - 1] : 0), ci.steps.length - 1);
  const lens = ci.steps[step].lens;
  const chosen = showToken(steps[step].token.text).trim();
  const ab = ablationFor(ins, call.id, step);
  const top = ab ? effects(ab).sort((a, b) => Math.abs(b.delta) - Math.abs(a.delta)).slice(0, 6) : [];
  return (
    <>
      <div>
        <p className="note" style={{ marginTop: 0 }}>Pick a token it wrote. Dotted ones also have the leave-one-out test.</p>
        <div className="chips pick">
          {steps.map((s, k) => s.token.text.startsWith("<|") ? null : (
            <button key={k} className={`chip${k === step ? " sel" : ""}${tested.includes(k) ? " tested" : ""}`}
              style={{ "--c": "var(--c-assistant)" } as React.CSSProperties} onClick={() => { setPicked(k); setAll(false); }}>
              {showToken(s.token.text)}
            </button>
          ))}
        </div>
      </div>
      <div className="inside2">
        <section>
          <h4>How “{chosen}” formed, layer by layer</h4>
          <p className="note">Its best guess after each layer, read from the bottom up{all ? "" : ": the output, and each layer where the guess changes"}.</p>
          <LayerTower lens={lens} only={all ? undefined : changeLayers(lens)} key={`${call.id}-${step}-${all}`} />
          <button className="ex-fold" onClick={() => setAll(!all)}>{all ? "Show only the layers where the guess changes" : `Show all ${lens.length} layers`}</button>
          <p className="note">Limits: this reads each layer with the model’s final output step (the “logit lens”). Early layers were not trained to be read this way, so treat them as a rough view.</p>
        </section>
        <section>
          <h4>What it relied on</h4>
          {ab ? (
            <>
              <p className="note">Each word of the document removed in turn and the model run again. Chance of “{chosen}” with everything: {pct(prob(ab.logprob))}.</p>
              <div className="bars loo">
                {top.map((e, i) => (
                  <div key={i} className={e.delta > 0 ? "win" : ""}>
                    <span className="tk">without {e.text.trim() || "␣"}</span>
                    <span className="tr"><div style={{ width: `${(e.without * 100).toFixed(1)}%`, background: e.delta > 0 ? "var(--acc)" : "var(--c-user)" }} /></span>
                    <span className="pv">{pct(e.without)}</span>
                  </div>
                ))}
              </div>
              <p className="note">The six words whose removal changed it most. Pink: the token became less likely without the word; blue: more likely.</p>
              <p className="note">Limits: removing a word also shifts every later word one place, and words can matter only in combination. A small change here is weak evidence.</p>
            </>
          ) : (
            <p className="note">The leave-one-out test was run only for the dotted tokens: it re-runs the model once for every word of the document.</p>
          )}
        </section>
      </div>
      <ForwardPassLink text={steps.slice(0, step).map((s) => s.token.text).join("")} from="run" />
    </>
  );
}
