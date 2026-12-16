/* A document as the messages it is made of, and what changed between two documents message by message.
 *
 * A block is a run of tokens with the same label (system prompt, tool menu, a user turn, a summary the app
 * injected, ...); chat-template markers separate blocks and are left out. Comparing blocks answers the
 * question a reader has: which messages did the app remove, add or keep? The token-level diff (diff.ts)
 * stays available for the exact text. */
import type { Token } from "../trace/schema.gen";
import { diffTokens, type OpKind } from "./diff";

type Segment = Token["segment"];
export interface Block { segment: Segment; text: string; tokens: number }
export interface BlockOp { kind: OpKind; block: Block }

export function blocksOf(tokens: Token[]): Block[] {
  const out: Block[] = [];
  let cur: Block | null = null;
  for (const t of tokens) {
    if (!cur || cur.segment !== t.segment) {
      cur = { segment: t.segment, text: "", tokens: 0 };
      out.push(cur);
    }
    cur.text += t.text;
    cur.tokens++;
  }
  return out.filter((b) => b.segment !== "frame").map((b) => ({ ...b, text: b.text.trim() }));
}

export function diffBlocks(before: Token[], after: Token[]): BlockOp[] {
  const a = blocksOf(before), b = blocksOf(after);
  // one pseudo-token per block: two blocks match when label and text are equal
  const key = (blocks: Block[]): Token[] => blocks.map((x, id) => ({ id, text: `${x.segment}\u0000${x.text}`, segment: x.segment }));
  return diffTokens(key(a), key(b)).flatMap((op) =>
    op.tokens.map((t) => ({ kind: op.kind, block: (op.kind === "add" ? b : a)[t.id as number] })));
}
