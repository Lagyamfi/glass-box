/* Generated from schema/trace.schema.json. Do not edit; run npm run types. */

export interface Trace {
  schema?: "glassbox-trace/0.1";
  id: string;
  title: string;
  /**
   * 0 harness only, 1 + token probabilities, 2 + model internals.
   */
  fidelity: 0 | 1 | 2;
  provenance: Provenance;
  model: ModelInfo;
  harness: Harness;
  events: (UserMessage | ModelCall | ToolCall | ToolResult | AssistantMessage | ContextEvent)[];
  attachments?: Attachment[];
  variant?: Variant | null;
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
  tools?: ToolDef[];
  sampling?: Sampling;
  /**
   * Name of the chat template, if known.
   */
  chat_template?: string | null;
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
  segment: "system" | "tools" | "user" | "assistant" | "tool_call" | "tool_result" | "frame";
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
