/* Turn the web model's raw outputs into the shapes the scenes already draw (glassbox-internals). */

export interface WebModelMeta {
  format: "glassbox-web-model/0.1";
  source_model: string;
  graph: string;
  /** External weights file next to the graph. */
  data?: string | null;
  layers: number;
  heads: number;
  top_k: number;
  lens_k: number;
  quantized: boolean;
}

export interface GraphOutputs {
  final_logprobs: Float32Array | number[];
  final_ids: number[];
  lens_logprobs: Float32Array | number[]; // [(L+1) * k]
  lens_ids: number[]; // [(L+1) * k]
  attention: Float32Array | number[]; // [L * heads * seq]
  attention_dims: number[]; // [L, heads, seq]
}

export interface LiveResult {
  tokens: { id: number; text: string }[];
  /** Top next-token candidates: [text, logprob]. */
  final: [string, number][];
  /** Logit lens, index 0 = embedding, last = output: [layer][rank] = [text, logprob]. */
  lens: [string, number][][];
  /** Attention of the last token, averaged over heads: [layer][position]. */
  attention: number[][];
  ms?: number;
}

export function toLiveResult(g: GraphOutputs, ids: number[], decode: (id: number) => string, meta: Pick<WebModelMeta, "lens_k">): LiveResult {
  const k = meta.lens_k;
  const layersPlusOne = g.lens_ids.length / k;
  const lens: [string, number][][] = [];
  for (let l = 0; l < layersPlusOne; l++) {
    lens.push(Array.from({ length: k }, (_, r) => [decode(g.lens_ids[l * k + r]), Number(g.lens_logprobs[l * k + r])] as [string, number]));
  }
  const [L, H, S] = g.attention_dims;
  const attention: number[][] = [];
  for (let l = 0; l < L; l++) {
    const row = new Array<number>(S).fill(0);
    for (let h = 0; h < H; h++) for (let s = 0; s < S; s++) row[s] += Number(g.attention[(l * H + h) * S + s]) / H;
    attention.push(row);
  }
  return {
    tokens: ids.map((id) => ({ id, text: decode(id) })),
    final: g.final_ids.map((id, i) => [decode(id), Number(g.final_logprobs[i])] as [string, number]),
    lens,
    attention,
  };
}
