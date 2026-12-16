/* Pure functions that turn a trace into what the scenes show. No React, so they are easy to test. */
import type {
  Alternative,
  AssistantMessage,
  ModelCall,
  Token,
  ToolCall,
  ToolResult,
  Trace,
  UserMessage,
} from "./schema.gen";

export type Segment = Token["segment"];
export type TraceEvent = Trace["events"][number];

export const SEGMENTS: Segment[] = ["system", "memory", "tools", "summary", "user", "assistant", "tool_call", "tool_result", "frame"];

export const prob = (logprob: number) => Math.exp(logprob);

export function modelCalls(trace: Trace): ModelCall[] {
  return trace.events.filter((e): e is ModelCall => e.type === "model_call");
}

export function userMessages(trace: Trace): UserMessage[] {
  return trace.events.filter((e): e is UserMessage => e.type === "user_message");
}

export function toolCallsOf(trace: Trace, modelCallId: string): ToolCall[] {
  return trace.events.filter((e): e is ToolCall => e.type === "tool_call" && e.model_call_id === modelCallId);
}

export function toolResultOf(trace: Trace, toolCallId: string): ToolResult | undefined {
  return trace.events.find((e): e is ToolResult => e.type === "tool_result" && e.tool_call_id === toolCallId);
}

export function answerOf(trace: Trace, turn: number): AssistantMessage | undefined {
  const ids = new Set(modelCalls(trace).filter((c) => c.turn === turn).map((c) => c.id));
  return trace.events.find((e): e is AssistantMessage => e.type === "assistant_message" && ids.has(e.model_call_id));
}

/** The call that wrote the final answer of a turn, and the call that asked for a tool, if any. */
export function callsOfTurn(trace: Trace, turn: number) {
  const calls = modelCalls(trace).filter((c) => c.turn === turn);
  return {
    toolRequest: calls.find((c) => c.output.stop_reason === "tool_use"),
    answer: calls.find((c) => c.output.stop_reason !== "tool_use"),
    all: calls,
  };
}

export function segmentCounts(call: ModelCall): Record<Segment, number> {
  const out = Object.fromEntries(SEGMENTS.map((s) => [s, 0])) as Record<Segment, number>;
  for (const t of call.input.tokens ?? []) out[t.segment]++;
  return out;
}

export interface Group {
  segment: Segment;
  text: string;
}

/** Consecutive tokens of the same segment, merged. */
export function groupTokens(tokens: Token[], from = 0): Group[] {
  const out: Group[] = [];
  for (const t of tokens.slice(from)) {
    const last = out[out.length - 1];
    if (last && last.segment === t.segment) last.text += t.text;
    else out.push({ segment: t.segment, text: t.text });
  }
  return out;
}

/** Index of the first token of a segment, or -1. */
export function firstTokenOf(tokens: Token[], segment: Segment): number {
  return tokens.findIndex((t) => t.segment === segment);
}

/**
 * Re-weight candidate probabilities at a temperature. The probability not covered by the stored
 * candidates is kept as one "other tokens" bucket (last entry, `other: true`), so at temperature 1
 * the numbers are exactly the model's. At other temperatures the bucket is an approximation.
 */
export function temper(alts: Alternative[], temperature: number): { text: string; p: number; other?: boolean }[] {
  const ps = alts.map((a) => Math.exp(a.logprob));
  const rest = Math.max(0, 1 - ps.reduce((a, b) => a + b, 0));
  const w = [...ps, rest].map((p) => Math.pow(p, 1 / temperature));
  const sum = w.reduce((a, b) => a + b, 0);
  return [...alts.map((a, i) => ({ text: a.text, p: w[i] / sum })), { text: "(other tokens)", p: w[alts.length] / sum, other: true }];
}

/** Pick an index from probabilities using a number in [0, 1). */
export function pick(ps: number[], r: number): number {
  let k = 0;
  while (k < ps.length - 1 && (r -= ps[k]) > 0) k++;
  return k;
}

export type ChatItem = { kind: "user" | "assistant" | "note"; text: string };

/** What the person sees in the chat window, up to and including a turn. */
export function chatView(trace: Trace, upToTurn = Infinity): ChatItem[] {
  const items: ChatItem[] = [];
  let turn = 0;
  for (const e of trace.events) {
    if (e.type === "user_message") {
      turn++;
      if (turn > upToTurn) break;
      items.push({ kind: "user", text: e.text });
    } else if (e.type === "tool_call") {
      items.push({ kind: "note", text: toolNote(e) });
    } else if (e.type === "assistant_message") {
      items.push({ kind: "assistant", text: e.text });
    }
  }
  return items;
}

function toolNote(c: ToolCall): string {
  if (c.name.includes("weather")) return "Checked the weather forecast";
  return `Used ${c.name.replace(/_/g, " ")}`;
}

/**
 * The request a harness would send for a given model call, in the shape of Anthropic's Messages API.
 * Built from the events before that call, so it is a faithful re-expression of the trace.
 */
export function messagesApiRequest(trace: Trace, call: ModelCall) {
  type Block = Record<string, unknown>;
  const messages: { role: "user" | "assistant"; content: string | Block[] }[] = [];
  const idx = trace.events.indexOf(call);
  const toolUseIds = new Map<string, string>();
  let n = 0;
  for (const e of trace.events.slice(0, idx)) {
    if (e.type === "user_message") messages.push({ role: "user", content: e.text });
    else if (e.type === "assistant_message") messages.push({ role: "assistant", content: e.text });
    else if (e.type === "tool_call") {
      const id = `toolu_${String(++n).padStart(2, "0")}`;
      toolUseIds.set(e.id, id);
      const block = { type: "tool_use", id, name: e.name, input: e.arguments };
      const last = messages[messages.length - 1];
      if (last?.role === "assistant" && Array.isArray(last.content)) last.content.push(block);
      else messages.push({ role: "assistant", content: [block] });
    } else if (e.type === "tool_result") {
      const block = {
        type: "tool_result",
        tool_use_id: toolUseIds.get(e.tool_call_id),
        content: typeof e.content === "string" ? e.content : JSON.stringify(e.content),
      };
      const last = messages[messages.length - 1];
      if (last?.role === "user" && Array.isArray(last.content)) last.content.push(block);
      else messages.push({ role: "user", content: [block] });
    }
  }
  return {
    model: "any-chat-model",
    max_tokens: 1024,
    ...(trace.harness.system_prompt ? { system: trace.harness.system_prompt } : {}),
    tools: (trace.harness.tools ?? []).map((t) => ({ name: t.name, description: t.description, input_schema: t.parameters })),
    messages,
  };
}

/** Tokens a typical extra question adds: growth between the last two answers, input plus output. */
export function tokensPerTurn(trace: Trace): number {
  const answers = modelCalls(trace).filter((c) => c.output.stop_reason !== "tool_use");
  if (answers.length < 2) return answers[0]?.input.token_count ?? 0;
  const size = (c: ModelCall) => c.input.token_count + (c.output.steps?.length ?? 0);
  return size(answers[answers.length - 1]) - size(answers[answers.length - 2]);
}

export const pct = (p: number) =>
  p >= 0.995 ? "99%+" : p < 0.001 ? "<0.1%" : p < 0.1 ? `${(p * 100).toFixed(1)}%` : `${Math.round(p * 100)}%`;

export const fmt = (n: number) => n.toLocaleString("en-GB");

/** Show whitespace so token boundaries are visible. */
export const showToken = (text: string, dots = false) => (dots ? text.replace(/ /g, "·") : text).replace(/\n/g, "↵");
