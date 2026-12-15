import { useState, type ReactNode } from "react";
import type { Step, Trace } from "./trace/schema.gen";
import {
  answerOf,
  callsOfTurn,
  chatView,
  firstTokenOf,
  fmt,
  messagesApiRequest,
  modelCalls,
  pct,
  pick,
  segmentCounts,
  showToken,
  temper,
  tokensPerTurn,
  toolCallsOf,
  toolResultOf,
  SEGMENTS,
} from "./trace/derive";
import {
  DocView, Generator, HOOD_LABEL, Json, LABEL, Legend, Panel, Phone, ProbBars, Stat, TokenChips,
} from "./components";
import { useMode } from "./mode";
import { LayerScene, LookedScene, WhatIfScene } from "./inside";
import { LiveScene } from "./live/LiveScene";

export interface TokenizerCompare {
  pairs: { lang: string; text: string }[];
  placeholder: boolean;
  rows: { tokenizer: string; model?: string; results: { lang: string; pieces: { id: number; text: string; partial: boolean }[] }[] }[];
}
export interface SceneProps { trace: Trace; extras: { tokenizers: TokenizerCompare } }
export interface Scene {
  id: string;
  nav: string;
  title: string;
  simple: string;
  hood: string;
  more?: string;
  dyk?: [string, string];
  View: (p: SceneProps) => ReactNode;
}

const toolSummary = (t: Trace) => t.harness.tools?.map((x) => `${x.name}: ${x.description}`).join("\n") ?? "";
const firstToolCall = (t: Trace) => {
  const req = callsOfTurn(t, 1).toolRequest;
  return req ? toolCallsOf(t, req.id)[0] : undefined;
};
const paramsB = (t: Trace) => (t.model.parameters ? `${(t.model.parameters / 1e9).toFixed(1)} billion` : "billions of");

function HoodOnly({ children }: { children: ReactNode }) {
  return <div className="only-hood">{children}</div>;
}

/* ---- 0 · the chat --------------------------------------------------------------------------- */
function ChatScene({ trace }: SceneProps) {
  const first = modelCalls(trace)[0];
  return (
    <>
      <Phone items={chatView(trace, 1)} />
      <HoodOnly><Panel title="Request 1, as an API call" note="Messages API shape"><Json value={messagesApiRequest(trace, first)} /></Panel></HoodOnly>
    </>
  );
}

/* ---- 1 · what's sent ------------------------------------------------------------------------ */
function SentScene({ trace }: SceneProps) {
  const c = modelCalls(trace)[0];
  const n = segmentCounts(c);
  return (
    <>
      <Panel>
        <div className="stats">
          <Stat value={n.user} label="tokens are your question" color="var(--c-user)" />
          <Stat value={c.input.token_count} label="tokens are sent in total" />
          <Stat value={n.tools} label="tokens are the tool menu" color="var(--c-tools)" />
        </div>
      </Panel>
      <Panel title="What the model actually receives" note="request 1">
        <Legend call={c} />
        <div className="scrollbox" style={{ marginTop: 10 }}><DocView call={c} toolSummary={toolSummary(trace)} /></div>
      </Panel>
    </>
  );
}

/* ---- 2 · tokens ----------------------------------------------------------------------------- */
function TokensScene({ trace, extras }: SceneProps) {
  const c = modelCalls(trace)[0];
  const tc = extras.tokenizers;
  return (
    <>
      <Panel title={`Request 1, cut into ${c.input.token_count} tokens`} note="colour shows which part each token belongs to">
        <div className="scrollbox" style={{ maxHeight: 300 }}><TokenChips tokens={c.input.tokens ?? []} ids /></div>
      </Panel>
      <Panel title="Same meaning, different price" note="▯ = part of a letter">
        <p className="note" style={{ margin: 0 }}>“{tc.pairs[0].text}” and its {tc.pairs[1].lang} translation, cut up by {tc.rows.length} different tokenizers.</p>
        {tc.rows.map((r) => {
          const [a, b] = r.results;
          return (
            <div key={r.tokenizer} style={{ marginTop: 12 }}>
              <b>{r.tokenizer}{r.model === trace.model.id ? " · the model used here" : ""}</b>
              {[a, b].map((res, k) => (
                <div className="srow" key={res.lang} style={{ marginTop: 4 }}>
                  <span className="lab">{res.lang}<b>{res.pieces.length} tokens{k === 1 ? ` · ${Math.round((b.pieces.length / a.pieces.length - 1) * 100)}% more` : ""}</b></span>
                  <div className="chips">
                    {res.pieces.map((p, i) => (
                      <span key={i} className={`chip${i % 2 ? " alt" : ""}`} style={{ "--c": `var(--c-${k ? "tool_result" : "user"})` } as React.CSSProperties}
                        title={p.partial ? "a fragment of a letter" : undefined}>{p.partial ? "▯" : p.text}</span>
                    ))}
                  </div>
                </div>
              ))}
            </div>
          );
        })}
        {tc.placeholder && <p className="note">Placeholder sentence; longer real text usually shows a bigger gap. GPT-2 splits “ɛ” into two meaningless byte fragments.</p>}
      </Panel>
    </>
  );
}

/* ---- 3 · the guess -------------------------------------------------------------------------- */
function GuessScene({ trace }: SceneProps) {
  const t1 = callsOfTurn(trace, 1);
  const moments = [
    t1.toolRequest && { name: "Should I use a tool?", step: t1.toolRequest.output.steps![0], why: "Before writing anything, the model chooses between calling the weather tool and just answering. Even that is a guess." },
    t1.answer && { name: "First word of the answer", step: t1.answer.output.steps![0], why: "With the forecast in the document, it picks how to start the reply." },
  ].filter(Boolean) as { name: string; step: Step; why: string }[];
  const [m, setM] = useState(0);
  const [temp, setTemp] = useState(1);
  const [picked, setPicked] = useState<{ text: string; p: number; other?: boolean } | null>(null);
  const cands = temper(moments[m].step.top ?? [], temp);
  return (
    <Panel>
      <div className="ctrl" style={{ marginBottom: 12 }}>
        <span className="seg">
          {moments.map((x, i) => (
            <button key={x.name} aria-pressed={i === m} onClick={() => { setM(i); setPicked(null); }}>{x.name}</button>
          ))}
        </span>
      </div>
      <p style={{ margin: "0 0 12px" }}>{moments[m].why}</p>
      <ProbBars cands={cands.filter((c) => !c.other)} winner={picked?.text} />
      <div className="ctrl" style={{ marginTop: 16 }}>
        <label htmlFor="q-t">Temperature <span className="mono">{temp.toFixed(1)}</span></label>
        <input id="q-t" type="range" min={0.1} max={2} step={0.1} value={temp} onChange={(e) => setTemp(+e.target.value)} />
        <button className="btn pri" onClick={() => { const k = pick(cands.map((c) => c.p), Math.random()); setPicked(cands[k]); }}>Roll the dice</button>
      </div>
      <p className="note">
        {picked
          ? picked.other
            ? `Picked one of the many less likely tokens (${pct(picked.p)} chance between them).`
            : `Picked “${showToken(picked.text)}” (${pct(picked.p)} chance). ${m === 0 ? (picked.text.includes("tool_call") ? "It will check the weather." : "It would answer without checking the forecast.") : ""}`
          : "Low temperature: nearly always the favourite. High: it takes more chances."}
      </p>
    </Panel>
  );
}

/* ---- 4 · word by word ----------------------------------------------------------------------- */
function WordScene({ trace }: SceneProps) {
  const c = callsOfTurn(trace, 1).toolRequest ?? modelCalls(trace)[0];
  return <Generator call={c} />;
}

/* ---- 5 · tool call -------------------------------------------------------------------------- */
function ToolScene({ trace }: SceneProps) {
  const t1 = callsOfTurn(trace, 1);
  const tc = firstToolCall(trace);
  const tr = tc && toolResultOf(trace, tc.id);
  const [k, setK] = useState(0);
  if (!t1.toolRequest || !tc || !tr || !t1.answer) return <Panel><p>This conversation has no tool call.</p></Panel>;
  const answer = t1.answer;
  const toks = answer.input.tokens ?? [];
  const from = Math.max(0, firstTokenOf(toks, "tool_call") - 4);
  const nodes: [string, string][] = [["Model", "writes a tool request"], ["App", "spots it, stops the model"], ["Weather service", "returns the forecast"], ["App", "adds it, runs the model again"]];
  const args = tc.arguments as Record<string, unknown>;
  const detail = [
    <><pre>{t1.toolRequest.output.text}</pre><p className="note">This is ordinary text the model wrote, in the format the tool menu described.</p></>,
    <p style={{ margin: 0 }}>The app reads it as: call <b>{tc.name}</b> with {Object.entries(args).map(([a, v], i) => <span key={a}>{i ? " and " : ""}{a} <b>{String(v)}</b></span>)}. The model is now idle. It isn’t waiting or thinking; it has simply stopped.</p>,
    <><pre>{JSON.stringify(tr.content, null, 2)}</pre>{tr.mocked && <p className="note">Made-up data for this demo.</p>}</>,
    <><Legend call={answer} /><div className="scrollbox" style={{ marginTop: 8, maxHeight: 300 }}><DocView call={answer} from={from} toolSummary={toolSummary(trace)} /></div>
      <p className="note">Request 2 is the whole of request 1, plus the tool request and this result: {answer.input.token_count} tokens.</p></>,
  ];
  return (
    <>
      <Panel>
        <div className="route">
          {nodes.map(([a, b], i) => (
            <button key={i} className={`node${i === k ? " on" : ""}`} onClick={() => setK(i)}><b>{a}</b><span>{b}</span></button>
          ))}
        </div>
        <div className="ctrl" style={{ marginTop: 14 }}><button className="btn pri" onClick={() => setK((k + 1) % 4)}>Next step</button></div>
      </Panel>
      <Panel title={`${nodes[k][0]} ${nodes[k][1]}`}>{detail[k]}</Panel>
      <HoodOnly><Panel title="Request 2, as an API call"><Json value={messagesApiRequest(trace, answer)} /></Panel></HoodOnly>
    </>
  );
}

/* ---- 6 · the answer ------------------------------------------------------------------------- */
function AnswerScene({ trace }: SceneProps) {
  const ans = callsOfTurn(trace, 1).answer!;
  const toks = ans.input.tokens ?? [];
  const bad = (s: string) => /likely rain|will rain/i.test(s) && !/won.t/i.test(s);
  const byTemp = new Map<number, string[]>();
  for (const s of ans.samples ?? []) byTemp.set(s.temperature, [...(byTemp.get(s.temperature) ?? []), s.text]);
  return (
    <>
      <Generator call={ans} contextFrom={Math.max(0, toks.length - 30)} />
      {byTemp.size > 0 && (
        <Panel title="Same document, different dice rolls" note="real samples, cut short">
          <p style={{ margin: "0 0 10px" }}>Switch randomness on and the same model, given the same forecast, writes a slightly different answer each time; turn it up and it takes bigger detours. Nothing checks any of these against the forecast. A pink edge marks an answer that contradicts it.</p>
          <div className="samples">
            {[...byTemp.entries()].map(([t, arr]) => (
              <div key={t} className="samples">
                <b style={{ marginTop: 6 }}>Temperature {t}</b>
                {arr.map((s, i) => <div key={i} className={`sample ${bad(s) ? "bad" : ""}`}>{s}…</div>)}
              </div>
            ))}
          </div>
        </Panel>
      )}
    </>
  );
}

/* ---- 7 · no memory -------------------------------------------------------------------------- */
function MemoryScene({ trace }: SceneProps) {
  const calls = modelCalls(trace);
  const max = Math.max(...calls.map((c) => c.input.token_count));
  const last = calls[calls.length - 1];
  const describe = (i: number) => {
    const c = calls[i];
    return `Question ${c.turn}, ${c.output.stop_reason === "tool_use" ? "before the tool" : "with forecast"}`;
  };
  return (
    <>
      <Panel title={`${userTurns(trace)} questions took ${calls.length} trips to the model`} note="bar length = tokens sent">
        <div className="stack">
          {calls.map((c, i) => {
            const n = segmentCounts(c);
            return (
              <div className="srow" key={c.id}>
                <span className="lab">{describe(i)}<b>{fmt(c.input.token_count)} tokens</b></span>
                <div style={{ width: `${(c.input.token_count / max) * 100}%` }}>
                  <div className="sbar">
                    {SEGMENTS.filter((s) => n[s]).map((s) => (
                      <div key={s} title={`${LABEL[s]}: ${n[s]}`} style={{ "--c": `var(--c-${s})`, width: `${(n[s] / c.input.token_count) * 100}%` } as React.CSSProperties} />
                    ))}
                  </div>
                </div>
              </div>
            );
          })}
        </div>
        <div style={{ marginTop: 12 }}><Legend call={last} /></div>
      </Panel>
      <Phone items={chatView(trace)} />
      <HoodOnly><Panel title={`Request ${calls.length}, as an API call`} note="the full history, again"><Json value={messagesApiRequest(trace, last)} /></Panel></HoodOnly>
    </>
  );
}
const userTurns = (t: Trace) => t.events.filter((e) => e.type === "user_message").length;

/* ---- 8 · context window --------------------------------------------------------------------- */
function ContextScene({ trace }: SceneProps) {
  const first = modelCalls(trace)[0];
  const base = first.input.token_count - segmentCounts(first).user;
  const per = tokensPerTurn(trace);
  const windows: [number, string][] = [
    [trace.model.context_window ?? 32768, "This small model"],
    [200000, "A large model (about 200k)"],
    [1000000, "Largest today (about 1M)"],
  ];
  const [w, setW] = useState(0);
  const [n, setN] = useState(2);
  const cap = windows[w][0];
  const total = base + n * per;
  const dropped = Math.max(0, Math.ceil((total - cap) / per));
  const kept = n - dropped;
  const used = Math.min(total, cap);
  return (
    <Panel title={`${fmt(cap)} token window`} note={`each weather question adds about ${per} tokens`}>
      <div className="ctrl" style={{ marginBottom: 12 }}>
        <span className="seg">{windows.map((x, i) => <button key={x[1]} aria-pressed={i === w} onClick={() => setW(i)}>{x[1]}</button>)}</span>
      </div>
      <div className="window">
        <div className="fill">
          <div style={{ width: `${(base / cap) * 100}%`, background: "var(--c-tools)" }} />
          {Array.from({ length: Math.min(kept, 400) }, (_, i) => (
            <div key={i} style={{ width: `${(per / cap) * 100}%`, background: i % 2 ? "var(--c-user)" : "var(--c-assistant)" }} />
          ))}
        </div>
      </div>
      <div className="ctrl" style={{ marginTop: 14 }}>
        <label htmlFor="c-n">Questions asked</label>
        <input id="c-n" type="range" min={2} max={400} value={n} onChange={(e) => setN(+e.target.value)} />
        <span className="mono">{n}</span>
      </div>
      <div className="stats" style={{ marginTop: 14 }}>
        <Stat value={fmt(used)} label="tokens in the document" />
        <Stat value={pct(used / cap)} label="of the window used" />
        <Stat value={dropped} label="oldest questions dropped" color="var(--acc)" />
      </div>
      <p className="note">
        {dropped
          ? `Full. To keep going, the app dropped the ${dropped} oldest questions; the model can no longer see them.`
          : `It fills up after about ${fmt(Math.floor((cap - base) / per))} questions like these. Pasted documents fill it far faster.`}
      </p>
    </Panel>
  );
}

/* ---- 9 · recap ------------------------------------------------------------------------------ */
function RecapScene() {
  const nodes: [string, string][] = [["App", "builds the document"], ["Model", "guesses one token, again and again"], ["App", "reads it: answer or tool request?"], ["App", "runs the tool, adds the result, back to the model"]];
  const myths: [string, string][] = [
    ["It remembers me", "The app resends the whole conversation every time."],
    ["It looks things up", "Only when the app runs a tool it asked for."],
    ["It knows its answer before writing", "It picks one token at a time, and the first choice steers the rest."],
    ["It learns from our chat", "Its numbers are fixed while you chat."],
    ["It reads words like we do", "It reads tokens. Some languages cost far more of them."],
    ["Someone checks the facts", "Nothing checks the output unless the app adds a step for it."],
  ];
  return (
    <>
      <Panel>
        <div className="route">{nodes.map(([a, b], i) => <div key={i} className="node on static"><b>{a}</b><span>{b}</span></div>)}</div>
        <p className="note">The last step loops back to the model until it answers in plain text, which goes to you.</p>
      </Panel>
      <Panel title="What people think, and what happens">
        <div className="myths">{myths.map(([a, b]) => <div key={a} className="myth"><s>{a}</s><span>{b}</span></div>)}</div>
      </Panel>
      <Panel title="Keep going">
        <p style={{ margin: 0 }}>
          <a href={`${import.meta.env.BASE_URL}forward-pass/`}>The forward pass</a>: this model, block by block, in your browser ·{" "}
          <a href={`${import.meta.env.BASE_URL}?view=explore`}>Trace explorer</a>: every recorded run, including memory, compaction and MCP
        </p>
        <p className="note">
          Elsewhere: <a href="https://poloclub.github.io/transformer-explainer/">Transformer Explainer</a> · <a href="https://bbycroft.net/llm">LLM Visualization</a> · <a href="https://www.3blue1brown.com/topics/neural-networks">3Blue1Brown: neural networks</a>
        </p>
      </Panel>
    </>
  );
}

export function scenes(trace: Trace): Scene[] {
  const p = paramsB(trace);
  const layers = trace.model.layers ?? "dozens of";
  const vocab = trace.model.vocab_size ? `about ${fmt(Math.round(trace.model.vocab_size / 1000) * 1000)}` : "a fixed list of";
  const user = trace.events.find((e) => e.type === "user_message")?.text ?? "";
  const answer1 = answerOf(trace, 1);
  return [
    { id: "the-chat", nav: "The chat", title: "This is all you normally see",
      simple: `You ask Ama, a chat assistant: “${user}” A few seconds later a sensible answer appears, as if someone checked the forecast for you. Step through to see what actually happened in between.`,
      hood: "Behind the chat window, the app sent a request to a language model. Below the phone is that first request, written in the shape Claude’s API uses: hidden instructions (system), a tool list, and the messages so far.",
      more: "Every token, probability and reply in this walkthrough comes from a real run of a small open model on this conversation. Only the weather data is made up.",
      View: ChatScene },
    { id: "whats-sent", nav: "What’s sent", title: "The model gets one long document, not your message",
      simple: "Before your question reaches the model, the app wraps it in text you never see: instructions that set the assistant’s name, tone and today’s date, and a menu of tools it may ask for. Your question is a small part at the end.",
      hood: "The chat template turns roles into plain text with markers like <|start_of_role|>user<|end_of_role|>. System, user and assistant aren’t separate channels; they are labels inside one string. Tool definitions are pasted in as JSON with instructions for the call format.",
      dyk: ["The model never sees a chat", "It sees one document whose last line is an open “Ama” part. Its only job is to continue that document."],
      View: SentScene },
    { id: "tokens", nav: "Tokens", title: "It reads tokens, not words",
      simple: "The document is cut into pieces called tokens. Common words are one token; rarer words are split into several. The model never sees letters, only a list of numbers, one per token.",
      hood: `Each chip is one token; hover one for its ID in a vocabulary of ${vocab} entries. Tokenizers are trained mostly on English web text, so other languages get chopped finer, which costs more and fills the context window faster.`,
      View: TokensScene },
    { id: "the-guess", nav: "The guess", title: "Everything the model does: guess the next token",
      simple: "Given the whole document, the model gives a score to every possible next token, turned into percentages. That is all it does. Here are its real top guesses at two moments in our conversation.",
      hood: `Token IDs pass through ${layers} transformer layers to produce one score per vocabulary entry (logits); softmax turns them into probabilities. Temperature divides the logits before softmax. Here it is applied to the stored top candidates.`,
      dyk: ["It isn’t learning from you", `The model’s ${p} numbers were fixed when training ended. Chatting with it doesn’t change them.`],
      View: GuessScene },
    { id: "word-by-word", nav: "Word by word", title: "One token, then the next, then the next",
      simple: "The app adds the chosen token to the end of the document and runs the model again on the longer document. Press Play to watch Ama’s first reply being written. It isn’t an answer: it’s a request to use a tool.",
      hood: "Autoregressive decoding: one forward pass per token, each conditioned on everything before it. This run used greedy decoding. A cache saves recomputing earlier tokens, but every new token is still a full pass through the network.",
      dyk: ["Every token is one run of the whole model", "That’s why replies appear word by word, why long answers cost more, and why AI companies charge per token."],
      View: WordScene },
    { id: "tool-call", nav: "Tool call", title: "The app, not the model, checks the weather",
      simple: "The model can only write text. When the app sees text in the agreed tool format, it stops the model, reads the request and calls a weather service. Then it pastes the result into the document and runs the model again.",
      hood: "In Claude’s API the reply comes back as a tool_use block with stop_reason \"tool_use\". Your code runs the tool and sends a new request with a tool_result. Repeating this until the model answers in plain text is what people call an agent.",
      more: "Here the tool result goes into the document as if the user had said it, wrapped in <tool_response> tags. The weather data is made up for this demo.",
      View: ToolScene },
    { id: "the-answer", nav: "The answer", title: "Back to the model, now with the facts",
      simple: `The document now holds the forecast. The model reads it all again from the top and writes the answer you saw${answer1 ? "" : ""}, one token at a time. Nothing checks that answer against the forecast.`,
      hood: "Turn 1 took two model calls: one wrote the tool request, the other wrote the answer. The samples below used the same request with random sampling, several seeds per temperature.",
      View: AnswerScene },
    { id: "layer-by-layer", nav: "Layer by layer", title: "Inside the model, the answer forms layer by layer",
      simple: `The model is a stack of ${layers} layers. Each one refines a running guess about the next token. Pick a word from Ama’s answer and read its tower from the bottom up: the early layers are noise, then a guess appears, sometimes changes its mind, and settles near the top.`,
      hood: "Logit lens: the model’s final normalisation and unembedding are applied to the residual stream after every layer, giving the next-token distribution the model would output if it stopped there. It is an approximation; early layers are not trained to be read this way.",
      dyk: ["It argued with itself first", "Pick “might” in the Accra answer. From about layer 27 the best guess is “should”, then “shouldn” (as in shouldn’t), “need” and “probably”; only from layer 37 does it settle on “might”. “umbrella” passes through “optional” and “small” on the way. The hedge you read is the last of several candidates."],
      View: ({ trace }) => <LayerScene trace={trace} /> },
    { id: "where-it-looked", nav: "Where it looked", title: "What the model used to decide",
      simple: "With a 5% chance of rain, why did Ama still say you “might” want an umbrella? We deleted each word of the document in turn and asked the model again. For “might” no single word decides: without “dust” or “sunshine” from the forecast it becomes less likely, without “rain” more likely, and no word moves it by more than about 17 points. Compare the “5” in “5%”: without the tool result’s “5%” its chance drops from 100% to 0. Switch to “Where it looked” to see its attention instead.",
      hood: "Leave-one-out ablation per word (tokens removed, model re-run, change in the chosen token’s probability), computed for selected steps. Attention is averaged over heads; position 0 is excluded as an attention sink. Attention indicates information flow, not causal importance; the ablation is the causal test.",
      more: "This is the same kind of question interpretability researchers ask, with simpler tools. Research methods such as attribution graphs trace the internal features involved, not just input words.",
      View: ({ trace }) => <LookedScene trace={trace} /> },
    { id: "what-if", nav: "What if?", title: "Change the forecast, change the answer",
      simple: "We ran the same conversation again with only the weather result changed. Nothing else in the document moved. The model has no opinion of its own about Accra’s weather; it follows what the tool pasted in.",
      hood: "Counterfactual runs: identical system prompt, tools and user turn; only the mocked tool result differs. Greedy decoding, so differences come from the input alone. The bars show the first-token distribution in each run.",
      View: ({ trace }) => <WhatIfScene trace={trace} /> },
    { id: "your-turn", nav: "Your turn", title: "Now try it yourself",
      simple: "Type any sentence and a real model, running on your own computer, guesses the next token. You can watch the guess form layer by layer and see which of your words it looked at. Press “Add” to let it keep writing, one token at a time.",
      hood: "Granite 4.0 1B, exported to ONNX with extra outputs (the logit lens for every layer and the last position’s attention), 4-bit weights, run with onnxruntime-web on WebGPU or WebAssembly in a worker. No KV cache: each step re-reads the whole text, which is fine for short examples.",
      more: "This is the same model as the recorded story, with its weights compressed to 4 bits so it fits in a browser. Its numbers differ slightly from the full-precision recording; strong predictions agree.",
      View: () => <LiveScene /> },
    { id: "no-memory", nav: "No memory", title: "It doesn’t remember you. The app resends everything",
      simple: "You ask a follow-up. The model has no memory of the first exchange. The app sends the whole conversation again, hidden instructions included, and the document grows with every step.",
      hood: "Each API request is stateless and carries the full history. Providers cache the repeated start of the document to save compute, but it is still sent and still counts towards the context window.",
      dyk: ["“Memory” features work the same way", "The app saves notes about you and pastes them into the hidden instructions of later chats."],
      View: MemoryScene },
    { id: "context-window", nav: "Context window", title: "The document has a size limit",
      simple: "The model can only read so many tokens at once: its context window. Drag the slider to keep chatting and watch it fill. When it is full, the app has to drop or summarise older messages. That is when assistants seem to forget early details.",
      hood: `This model’s window is ${fmt(trace.model.context_window ?? 0)} tokens; large commercial models are commonly in the hundreds of thousands, some around a million. Cost and latency grow with length, and recall of details in the middle of very long documents can drop.`,
      View: ContextScene },
    { id: "recap", nav: "Recap", title: "The whole trick, in one loop",
      simple: "A model that guesses the next token, wrapped in an app that builds the document, runs the loop and uses tools. Every assistant you have used is a variation on this.",
      hood: "Model: a fixed function from tokens to next-token probabilities. Harness: prompt assembly, sampling, tool execution, context management, plus memory, retrieval and safety checks layered on top. To see inside the model itself, see the links below.",
      View: RecapScene },
  ];
}

export { HOOD_LABEL, useMode };
