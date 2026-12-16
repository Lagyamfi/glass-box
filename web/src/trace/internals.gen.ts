/* Generated from schema/internals.schema.json. Do not edit; run npm run types. */

export interface Internals {
  schema?: "glassbox-internals/0.1";
  trace_id: string;
  model_id: string;
  lens_top_k: number;
  attention_top_k: number;
  notes?: string[];
  calls: CallInternals[];
  ablations?: Ablation[];
}
export interface CallInternals {
  model_call_id: string;
  input_length: number;
  steps: StepInternals[];
}
export interface StepInternals {
  /**
   * Logit lens: top guesses read out after each layer. Index 0 is the embedding, index L the final layer (the real output).
   */
  lens: [string, number][][];
  /**
   * Per layer, the positions this step attended to most (mean over heads, position 0 excluded as an attention sink).
   */
  attention: [number, number][][];
  /**
   * Top positions averaged over all layers.
   */
  attention_mean: [number, number][];
}
/**
 * Leave-one-out: remove each word of the input in turn and measure the target token's probability.
 */
export interface Ablation {
  model_call_id: string;
  step: number;
  target: string;
  /**
   * Log-probability of the target with nothing removed.
   */
  logprob: number;
  effects: WordEffect[];
}
export interface WordEffect {
  /**
   * First token position of the word in the call's input.
   */
  start: number;
  /**
   * One past the last token position.
   */
  end: number;
  text: string;
  segment: "system" | "tools" | "user" | "assistant" | "tool_call" | "tool_result" | "memory" | "summary" | "frame";
  /**
   * Log-probability of the target token with this word removed.
   */
  logprob: number;
}
