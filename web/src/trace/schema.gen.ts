/* Generated from schema/trace.schema.json. Do not edit; run npm run types. */

export interface Trace {
  schema?: "glassbox-trace/0.1" | "glassbox-trace/0.2" | "glassbox-trace/0.3";
  id: string;
  title: string;
  /**
   * What the run teaches, e.g. 'tools', 'mcp', 'memory', 'context'.
   */
  topic?: string | null;
  notice?: Notice[];
  /**
   * 0 harness only, 1 + token probabilities, 2 + model internals.
   */
  fidelity: 0 | 1 | 2;
  provenance: Provenance;
  model: ModelInfo;
  harness: Harness;
  events: (
    | SessionStart
    | ToolDiscovery
    | MemoryRead
    | MemoryWrite
    | UserMessage
    | ModelCall
    | ToolCall
    | ToolResult
    | AssistantMessage
    | ContextEvent
  )[];
  attachments?: Attachment[];
  variant?: Variant | null;
}
/**
 * Something worth noticing in a run, written by a person, pointing at the event that shows it.
 */
export interface Notice {
  text: string;
  /**
   * Id of the event that shows it.
   */
  event?: string | null;
}
export interface Provenance {
  kind: "recorded" | "live" | "imported";
  /**
   * What produced the trace, e.g. 'glassbox-recorder 0.1' or 'claude-code transcript'.
   */
  source: string;
  /**
   * ISO 8601 timestamp.
   */
  created: string;
  /**
   * Honesty notes shown to readers, e.g. which data is mocked.
   */
  notes?: string[];
  /**
   * Git commit of the code that recorded the trace.
   */
  commit?: string | null;
}
export interface ModelInfo {
  /**
   * Model identifier, e.g. 'Qwen/Qwen2.5-1.5B-Instruct'.
   */
  id: string;
  revision?: string | null;
  parameters?: number | null;
  layers?: number | null;
  attention_heads?: number | null;
  /**
   * Per-layer kind for hybrid models.
   */
  layer_types?: string[] | null;
  vocab_size?: number | null;
  context_window?: number | null;
  open_weights?: boolean;
}
export interface Harness {
  /**
   * The app or harness, e.g. 'Ama (demo chat app)'.
   */
  name: string;
  system_prompt?: string | null;
  /**
   * Every tool offered to the model, after discovery.
   */
  tools?: ToolDef[];
  sampling?: Sampling;
  /**
   * Name of the chat template, if known.
   */
  chat_template?: string | null;
  context?: ContextPolicy | null;
  /**
   * Whether the harness keeps memories between sessions.
   */
  memory?: boolean;
}
export interface ToolDef {
  name: string;
  description: string;
  /**
   * JSON Schema of the tool's arguments.
   */
  parameters: {
    [k: string]: unknown;
  };
}
export interface Sampling {
  strategy?: "greedy" | "sample" | "unknown";
  temperature?: number | null;
  top_p?: number | null;
  top_k?: number | null;
  repetition_penalty?: number | null;
  seed?: number | null;
}
/**
 * What the harness does when the document would exceed its token budget.
 */
export interface ContextPolicy {
  kind?: "none" | "truncate" | "compact";
  /**
   * Most tokens the harness lets a document have.
   */
  budget?: number | null;
  /**
   * Instruction used for compaction calls.
   */
  summary_prompt?: string | null;
}
/**
 * A new conversation: the harness starts a fresh message list (only memory carries over).
 */
export interface SessionStart {
  type: "session_start";
  id: string;
  /**
   * Session number, starting at 1.
   */
  session: number;
}
/**
 * The harness learns which tools exist. For MCP servers this is a real exchange (initialize, tools/list).
 */
export interface ToolDiscovery {
  type: "tool_discovery";
  id: string;
  source: "python" | "mock" | "mcp" | "memory";
  /**
   * MCP server name, or the module providing the tools.
   */
  server?: string | null;
  tools: ToolDef[];
  messages?: McpMessage[];
}
/**
 * One JSON-RPC message between the harness (MCP client) and an MCP server.
 */
export interface McpMessage {
  direction: "to_server" | "from_server";
  payload: {
    [k: string]: unknown;
  };
}
/**
 * Saved memories pasted into the document at the start of a session.
 */
export interface MemoryRead {
  type: "memory_read";
  id: string;
  items: string[];
  injected_into?: "system_prompt";
}
/**
 * The harness saved a memory because the model asked it to (with a tool call).
 */
export interface MemoryWrite {
  type: "memory_write";
  id: string;
  tool_call_id: string;
  item: string;
}
export interface UserMessage {
  type: "user_message";
  id: string;
  text: string;
}
export interface ModelCall {
  type: "model_call";
  id: string;
  /**
   * Which user turn this call serves, starting at 1.
   */
  turn: number;
  /**
   * 'compaction': the harness asked the model to summarise older messages.
   */
  purpose?: "reply" | "compaction";
  session?: number | null;
  input: ModelInput;
  output: ModelOutput;
  samples?: Sample[];
  timing?: Timing | null;
}
export interface ModelInput {
  /**
   * The exact rendered document, when known.
   */
  text?: string | null;
  tokens?: Token[] | null;
  token_count: number;
  token_count_estimated?: boolean;
}
export interface Token {
  /**
   * Vocabulary id; absent when the tokenizer is not public.
   */
  id?: number | null;
  text: string;
  segment: "system" | "tools" | "user" | "assistant" | "tool_call" | "tool_result" | "memory" | "summary" | "frame";
}
export interface ModelOutput {
  text: string;
  steps?: Step[] | null;
  stop_reason?: "end_turn" | "tool_use" | "max_tokens" | "unknown";
}
/**
 * One generated token and what else the model considered.
 */
export interface Step {
  token: Token;
  logprob?: number | null;
  /**
   * Top candidates, most likely first; includes the chosen token if it ranked.
   */
  top?: Alternative[];
}
export interface Alternative {
  text: string;
  id?: number | null;
  logprob: number;
}
/**
 * An alternative completion of the same input, e.g. for showing randomness.
 */
export interface Sample {
  temperature: number;
  seed?: number | null;
  max_tokens?: number | null;
  text: string;
  truncated?: boolean;
}
export interface Timing {
  started?: string | null;
  duration_ms?: number | null;
}
export interface ToolCall {
  type: "tool_call";
  id: string;
  model_call_id: string;
  name: string;
  arguments: {
    [k: string]: unknown;
  };
  /**
   * The text the model wrote to request the call.
   */
  raw?: string | null;
}
export interface ToolResult {
  type: "tool_result";
  id: string;
  tool_call_id: string;
  content: unknown;
  mocked?: boolean;
  source?: ("python" | "mock" | "mcp" | "memory") | null;
  server?: string | null;
  /**
   * MCP messages exchanged for this call.
   */
  messages?: McpMessage[];
}
export interface AssistantMessage {
  type: "assistant_message";
  id: string;
  model_call_id: string;
  text: string;
}
export interface ContextEvent {
  type: "context_event";
  id: string;
  kind: "truncation" | "compaction";
  tokens_before?: number | null;
  tokens_after?: number | null;
  budget?: number | null;
  /**
   * How many messages left the document.
   */
  removed_messages?: number | null;
  /**
   * Compaction: the summary that replaced them.
   */
  summary?: string | null;
  /**
   * Compaction: the model call that wrote the summary.
   */
  model_call_id?: string | null;
  note?: string | null;
}
/**
 * A sidecar file with more detail, loaded only when needed (e.g. model internals).
 */
export interface Attachment {
  kind: "internals";
  /**
   * Path relative to the trace file.
   */
  path: string;
  description?: string | null;
}
/**
 * This trace is a what-if copy of another, with one thing changed.
 */
export interface Variant {
  /**
   * Id of the original trace.
   */
  of: string;
  /**
   * What was changed, in plain words.
   */
  change: string;
  /**
   * Short machine key for the change, e.g. 'rain-90'.
   */
  key: string;
}
