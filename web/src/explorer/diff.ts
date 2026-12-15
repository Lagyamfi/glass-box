/* What changed between two documents the model read, token by token.
 *
 * Myers' O((N+M)·D) diff on token texts: exact (a shortest edit script), and fast here because
 * consecutive model calls mostly share their text (D is small). Used to show what the app added
 * (tool results, memories, a summary) or removed (truncation, compaction) between two calls. */
import type { Token } from "../trace/schema.gen";

export type OpKind = "same" | "add" | "del";
export interface Op { kind: OpKind; tokens: Token[] }

export function diffTokens(a: Token[], b: Token[]): Op[] {
  const A = a.map((t) => t.text), B = b.map((t) => t.text);
  const n = A.length, m = B.length, max = n + m, off = max + 1;
  const v = new Int32Array(2 * max + 3);
  const history: Int32Array[] = [];
  let done = n === 0 && m === 0;
  for (let d = 0; d <= max && !done; d++) {
    history.push(v.slice());
    for (let k = -d; k <= d; k += 2) {
      let x = k === -d || (k !== d && v[off + k - 1] < v[off + k + 1]) ? v[off + k + 1] : v[off + k - 1] + 1;
      let y = x - k;
      while (x < n && y < m && A[x] === B[y]) { x++; y++; }
      v[off + k] = x;
      if (x >= n && y >= m) { done = true; break; }
    }
  }
  // Walk back through the saved frontiers to recover the edit script.
  const rev: { kind: OpKind; token: Token }[] = [];
  let x = n, y = m;
  for (let d = history.length - 1; d >= 0; d--) {
    const hv = history[d], k = x - y;
    const prevK = k === -d || (k !== d && hv[off + k - 1] < hv[off + k + 1]) ? k + 1 : k - 1;
    const prevX = hv[off + prevK], prevY = prevX - prevK;
    while (x > prevX && y > prevY) { rev.push({ kind: "same", token: a[x - 1] }); x--; y--; }
    if (d > 0) {
      if (x === prevX) rev.push({ kind: "add", token: b[y - 1] });
      else rev.push({ kind: "del", token: a[x - 1] });
    }
    x = prevX; y = prevY;
  }
  while (x > 0 && y > 0) { rev.push({ kind: "same", token: a[x - 1] }); x--; y--; }
  const ops: Op[] = [];
  for (let i = rev.length - 1; i >= 0; i--) {
    const { kind, token } = rev[i];
    const last = ops[ops.length - 1];
    if (last && last.kind === kind) last.tokens.push(token);
    else ops.push({ kind, tokens: [token] });
  }
  return ops;
}

/** Fold coincidental matches into the surrounding change, so a summary that happens to share words with
 * the messages it replaced reads as what it is: removed text and new text. An unchanged run between two
 * changes is folded when it is no longer than the change on either side of it (the semantic cleanup rule of
 * diff-match-patch), or shorter than `minKeep` tokens: apps add and remove whole messages, and a message that
 * really stayed is longer than that once its role markers are counted. */
export function cleanup(ops: Op[], minKeep = 12): Op[] {
  let out = ops.map((o) => ({ kind: o.kind, tokens: [...o.tokens] }));
  for (let changed = true; changed; ) {
    changed = false;
    for (let i = 0; i < out.length; i++) {
      if (out[i].kind !== "same") continue;
      const before = edits(out, i, -1), after = edits(out, i, 1);
      const len = out[i].tokens.length;
      const between = before.add + before.del > 0 && after.add + after.del > 0;
      const small = len < minKeep || (len <= Math.max(before.add, before.del) && len <= Math.max(after.add, after.del));
      if (between && small) {
        const t = out[i].tokens;
        out.splice(i, 1, { kind: "del", tokens: t }, { kind: "add", tokens: [...t] });
        changed = true;
      }
    }
    out = normalise(out);
  }
  return out;
}

/** Sizes of the run of changes next to position i, in direction dir. */
function edits(ops: Op[], i: number, dir: 1 | -1) {
  const c = { add: 0, del: 0 };
  for (let j = i + dir; j >= 0 && j < ops.length && ops[j].kind !== "same"; j += dir) c[ops[j].kind as "add" | "del"] += ops[j].tokens.length;
  return c;
}

/** Within each run of changes, removed text first, then added text; merge neighbours of the same kind. */
function normalise(ops: Op[]): Op[] {
  const out: Op[] = [];
  for (let i = 0; i < ops.length; ) {
    if (ops[i].kind === "same") { push(out, ops[i++]); continue; }
    const del: Token[] = [], add: Token[] = [];
    while (i < ops.length && ops[i].kind !== "same") (ops[i].kind === "del" ? del : add).push(...ops[i++].tokens);
    if (del.length) push(out, { kind: "del", tokens: del });
    if (add.length) push(out, { kind: "add", tokens: add });
  }
  return out;
}

function push(out: Op[], op: Op) {
  const last = out[out.length - 1];
  if (last && last.kind === op.kind) last.tokens.push(...op.tokens);
  else out.push(op);
}

export function countOps(ops: Op[]) {
  const c = { same: 0, add: 0, del: 0 };
  for (const o of ops) c[o.kind] += o.tokens.length;
  return c;
}
