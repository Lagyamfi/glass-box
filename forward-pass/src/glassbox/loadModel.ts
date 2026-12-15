// Glass Box: load a forward-pass model whose weights sit in a separate file next to the graph,
// keeping both in the Cache API so a second visit does not download 1.2 GB again.
import * as ort from 'onnxruntime-web/webgpu';
import { MODEL_URL } from './config';

export interface ForwardPassMeta {
	format: string;
	graph: string;
	data: string;
	layer_num: number;
	attention_head_num: number;
	dimension: number;
}

const CACHE = 'glassbox-forward-pass-v1';

async function fetchCached(url: string, onBytes: (n: number) => void): Promise<Uint8Array> {
	let cache: Cache | null = null;
	try {
		cache = await caches.open(CACHE);
		const hit = await cache.match(url);
		if (hit) {
			const buf = new Uint8Array(await hit.arrayBuffer());
			onBytes(buf.length);
			return buf;
		}
	} catch {
		cache = null; // private windows can refuse the Cache API; just download
	}
	const res = await fetch(url);
	if (!res.ok || !res.body) throw new Error(`Could not download ${url} (${res.status})`);
	const reader = res.body.getReader();
	const parts: Uint8Array[] = [];
	let size = 0;
	for (;;) {
		const { done, value } = await reader.read();
		if (done) break;
		parts.push(value);
		size += value.length;
		onBytes(value.length);
	}
	const out = new Uint8Array(size);
	let at = 0;
	for (const p of parts) {
		out.set(p, at);
		at += p.length;
	}
	try {
		await cache?.put(url, new Response(out));
	} catch {
		/* quota exceeded: fine, it was downloaded */
	}
	return out;
}

export async function loadForwardPassModel(onProgress?: (loaded: number, total: number) => void) {
	const meta = (await (await fetch(`${MODEL_URL}/glassbox-forward-pass.json`)).json()) as ForwardPassMeta;
	const graphUrl = `${MODEL_URL}/onnx/${meta.graph}`;
	const dataUrl = `${MODEL_URL}/onnx/${meta.data}`;
	const total = (
		await Promise.all(
			[graphUrl, dataUrl].map(async (u) =>
				Number((await fetch(u, { method: 'HEAD' })).headers.get('content-length') ?? 0)
			)
		)
	).reduce((a, b) => a + b, 0);
	let loaded = 0;
	const tick = (n: number) => onProgress?.((loaded += n), total);
	const [graph, data] = await Promise.all([fetchCached(graphUrl, tick), fetchCached(dataUrl, tick)]);
	const gpu =
		'gpu' in navigator &&
		!!(await (navigator as unknown as { gpu: { requestAdapter(): Promise<unknown> } }).gpu.requestAdapter());
	const session = await ort.InferenceSession.create(graph, {
		executionProviders: gpu ? ['webgpu', 'wasm'] : ['wasm'],
		externalData: [{ path: meta.data, data }]
	});
	return { session, meta, backend: gpu ? 'webgpu' : 'wasm' };
}

/** The graph's stacked outputs, in the per-head shape Transformer Explainer's components read. */
export function toTeOutputs(results: Record<string, ort.Tensor>) {
	const [L, H, S] = results.attn_softmax.dims as number[];
	// Upstream's type says number[][]; masked entries are null at runtime there too.
	const outputs: Record<string, { data: number[][]; dims: number[]; size: number }> = {};
	const stages: [string, string][] = [
		['attn_raw', 'attn'],
		['attn_scaled', 'attn_scaled'],
		['attn_masked', 'attn_masked'],
		['attn_softmax', 'attn_softmax'],
		['attn_softmax', 'attn_dropout'] // no dropout at inference: identical to the softmax
	];
	for (const [src, suffix] of stages) {
		const d = results[src].data as Float32Array;
		for (let l = 0; l < L; l++)
			for (let h = 0; h < H; h++) {
				const base = (l * H + h) * S * S;
				const rows: (number | null)[][] = [];
				for (let i = 0; i < S; i++) {
					const row: (number | null)[] = [];
					for (let j = 0; j < S; j++) {
						const v = d[base + i * S + j];
						row.push(Number.isFinite(v) ? v : null); // masked (-inf) as null, like upstream's data
					}
					rows.push(row);
				}
				outputs[`block_${l}_attn_head_${h}_${suffix}`] = { data: rows as number[][], dims: [S, S], size: S * S };
			}
	}
	return { logits: Array.from(results.final_logits.data as Float32Array), outputs };
}
