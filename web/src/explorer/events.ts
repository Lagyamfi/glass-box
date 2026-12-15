/* Plain-words labels for every event in a trace, and the links between events. */
import type { Trace } from "../trace/schema.gen";

export type Event = Trace["events"][number];
export type Lane = "app" | "user" | "model" | "tool" | "memory" | "context";

export interface Described {
  lane: Lane;
  title: string;
  detail?: string;
  /** CSS colour variable for the timeline marker. */
  color: string;
}

const short = (s: string, n = 70) => (s.length > n ? `${s.slice(0, n - 1)}…` : s);
const json = (v: unknown) => (typeof v === "string" ? v : JSON.stringify(v));

export function describe(e: Event): Described {
  switch (e.type) {
    case "session_start":
      return { lane: "app", title: `Session ${e.session} starts`, detail: "A fresh document: nothing from earlier sessions except saved memories.", color: "var(--c-frame)" };
    case "tool_discovery": {
      const where = e.source === "mcp" ? `MCP server “${e.server}”` : e.source === "memory" ? "the app’s memory" : e.source === "mock" ? "recorded demo results" : `Python (${e.server ?? "local"})`;
      return { lane: "tool", title: `Tools found: ${e.tools.map((t) => t.name).join(", ")}`, detail: `From ${where}.`, color: "var(--c-tools)" };
    }
    case "memory_read":
      return { lane: "memory", title: e.items.length ? `${e.items.length} memor${e.items.length === 1 ? "y" : "ies"} added to the instructions` : "No saved memories yet", detail: e.items.join(" · ") || undefined, color: "var(--c-system)" };
    case "memory_write":
      return { lane: "memory", title: "Memory saved", detail: e.item, color: "var(--c-system)" };
    case "user_message":
      return { lane: "user", title: "User", detail: short(e.text), color: "var(--c-user)" };
    case "model_call": {
      const what = e.purpose === "compaction" ? "Model call (summary for compaction)" : e.output.stop_reason === "tool_use" ? "Model call → asks for a tool" : "Model call → answer";
      return { lane: "model", title: what, detail: `${e.input.token_count ?? e.input.tokens?.length ?? "?"} tokens in, ${e.output.steps?.length ?? "?"} out`, color: "var(--acc)" };
    }
    case "tool_call":
      return { lane: "tool", title: `Tool call: ${e.name}`, detail: short(json(e.arguments)), color: "var(--c-tool_call)" };
    case "tool_result": {
      const how = e.source === "mcp" ? `via MCP (${e.server})` : e.mocked ? "mocked result" : e.source === "memory" ? "app memory" : e.source === "python" ? "Python function" : "";
      return { lane: "tool", title: `Tool result${how ? ` · ${how}` : ""}`, detail: short(json(e.content)), color: "var(--c-tool_result)" };
    }
    case "assistant_message":
      return { lane: "user", title: "Answer shown to the user", detail: short(e.text), color: "var(--c-assistant)" };
    case "context_event":
      return { lane: "context", title: e.kind === "compaction" ? "Context compacted" : "Context truncated",
        detail: `${e.tokens_before ?? "?"} → ${e.tokens_after ?? "?"} tokens${e.budget ? ` (budget ${e.budget})` : ""}${e.removed_messages ? `, ${e.removed_messages} messages removed` : ""}`,
        color: "var(--c-tools)" };
  }
}

type ModelCallEvent = Extract<Event, { type: "model_call" }>;

/** The model call this one should be compared with: the previous reply call in the same session. */
export function previousCall(events: Event[], call: ModelCallEvent): ModelCallEvent | undefined {
  if (call.purpose === "compaction") return undefined;
  let prev: ModelCallEvent | undefined;
  for (const e of events) {
    if (e.type === "session_start" && prev && (call.session ?? 1) !== (prev.session ?? 1)) prev = undefined;
    if (e === call) return prev && (prev.session ?? 1) === (call.session ?? 1) ? prev : undefined;
    if (e.type === "model_call" && e.purpose !== "compaction") prev = e;
  }
  return undefined;
}
