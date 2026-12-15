// Glass Box: precomputed examples (shown while the model downloads) are stored compactly: the raw
// query.key scores (full matrix: they are computed for future positions too, then masked) and the top
// next-token scores.
// Scaled, masked and softmax matrices are derived here exactly as the model computes them.

export interface CompactExample {
	prompt: string;
	tokens: string[];
	tokenIds: number[];
	layers: number;
	heads: number;
	scaling: number;
	vocab: number;
	/** [layer][head] -> raw scores, S x S row by row. */
	raw: number[][][];
	/** Top next-token scores: [tokenId, logit]. */
	top: [number, number][];
	/** Display text of the first candidates in `top`. */
	topTokens: string[];
}

/**
 * The first prediction, drawn before the tokenizer loads. Same maths as topKSampling in utils/data.ts
 * with the page's starting settings (top-k 5, temperature 0.8); the page recomputes it once it runs.
 */
function firstPrediction(c: CompactExample, k = 5, temperature = 0.8) {
	const rows = c.topTokens.map((token, i) => {
		const [tokenId, logit] = c.top[i];
		const scaledLogit = logit / temperature;
		return { tokenId, token, logit, scaledLogit, topKLogit: i < k ? scaledLogit : -Infinity };
	});
	const m = rows[0].scaledLogit;
	const exp = rows.map((r) => (r.topKLogit === -Infinity ? 0 : Math.exp(r.topKLogit - m)));
	const z = exp.reduce((a, b) => a + b, 0);
	const probabilities = rows.map((r, i) => ({
		...r,
		token: r.token.replace(/\n/g, '[NEWLINE]').replace(/\t/g, '[TAB]'),
		rank: i,
		expLogit: exp[i],
		probability: exp[i] / z
	}));
	return { probabilities, sampled: probabilities[0] };
}

export function expandExample(c: CompactExample) {
	const S = c.tokens.length;
	const outputs: Record<string, { data: number[][]; dims: number[]; size: number }> = {};
	for (let l = 0; l < c.layers; l++)
		for (let h = 0; h < c.heads; h++) {
			const flat = c.raw[l][h];
			const raw: number[][] = [];
			const scaled: number[][] = [];
			const masked: (number | null)[][] = [];
			const soft: number[][] = [];
			for (let i = 0; i < S; i++) {
				const r = flat.slice(i * S, (i + 1) * S);
				const sc = r.map((v) => v * c.scaling);
				const visible = sc.slice(0, i + 1);
				const m = Math.max(...visible);
				const e = visible.map((v) => Math.exp(v - m));
				const z = e.reduce((a, b) => a + b, 0);
				raw.push(r);
				scaled.push(sc);
				masked.push(sc.map((v, j) => (j <= i ? v : null)));
				soft.push(sc.map((_, j) => (j <= i ? e[j] / z : 0)));
			}
			const put = (suffix: string, data: unknown) =>
				(outputs[`block_${l}_attn_head_${h}_${suffix}`] = { data: data as number[][], dims: [S, S], size: S * S });
			put('attn', raw);
			put('attn_scaled', scaled);
			put('attn_masked', masked);
			put('attn_softmax', soft);
			put('attn_dropout', soft);
		}
	const logits = new Array<number>(c.vocab).fill(-1e4);
	for (const [id, v] of c.top) logits[id] = v;
	return { prompt: c.prompt, tokens: c.tokens, tokenIds: c.tokenIds, logits, outputs, ...firstPrediction(c) };
}
