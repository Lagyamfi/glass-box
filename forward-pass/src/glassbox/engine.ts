// Glass Box: the forward pass on a local engine instead of in the browser.
//
// `python -m glassbox.serve.local` (pipeline/glassbox/serve/local.py) runs the same graph and weights with
// onnxruntime on the visitor's own machine. Opening the page with ?engine=local sends each pass there:
// token ids go out, the logits and attention come back, and everything after that is the page's usual code.
// No imports, so plain Node can test it (engine.test.ts).

export const DEFAULT_ENGINE = 'http://127.0.0.1:8765';
export const ENGINE_FORMAT = 'glassbox-forward/0.1';
const KEY = 'glassbox.engine';

/**
 * What `?engine=` asks for: an engine address, 'browser' (stop using an engine), or null (nothing asked).
 * Only this machine's own address is accepted: a link must not be able to send what a visitor types to
 * some other server.
 */
export function parseEngineChoice(value: string | null): string | 'browser' | null {
	if (!value) return null;
	if (value === 'browser') return 'browser';
	if (value === 'local') return DEFAULT_ENGINE;
	let url: URL;
	try {
		url = new URL(value);
	} catch {
		return null;
	}
	const loopback = url.hostname === '127.0.0.1' || url.hostname === 'localhost';
	if (url.protocol !== 'http:' || !loopback || url.username || url.password) return null;
	return url.origin;
}

type Store = Pick<Storage, 'getItem' | 'setItem' | 'removeItem'>;

/** The engine this visitor uses: from the address bar, else what an earlier visit chose. */
export function wantedEngine(search: string, storage?: Store | null): string | null {
	const asked = parseEngineChoice(new URLSearchParams(search).get('engine'));
	try {
		if (asked === 'browser') storage?.removeItem(KEY);
		else if (asked) storage?.setItem(KEY, asked);
		else return parseEngineChoice(storage?.getItem(KEY) ?? null) as string | null;
	} catch {
		/* storage refused (private window): the address bar still works */
	}
	return asked === 'browser' ? null : asked;
}

export interface EngineInfo {
	format: string;
	model: string;
	layers: number;
	heads: number;
	vocab: number;
	max_tokens: number;
	runtime: string;
	provider: string;
	threads: number;
}

export interface EngineTensor {
	data: Float32Array;
	dims: number[];
}

/** One pass as the engine sends it (see `pack` in pipeline/glassbox/forward.py for the layout). */
export function unpack(buffer: ArrayBuffer): { ms: number; tensors: Record<string, EngineTensor> } {
	const n = new DataView(buffer).getUint32(0, true);
	const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, n)));
	if (header.format !== ENGINE_FORMAT) throw new Error(`unexpected reply format ${header.format}`);
	const tensors: Record<string, EngineTensor> = {};
	for (const t of header.tensors as { name: string; dims: number[]; offset: number; length: number }[])
		tensors[t.name] = { data: new Float32Array(buffer, 4 + n + t.offset * 4, t.length), dims: t.dims };
	return { ms: header.ms, tensors };
}

type Fetch = typeof fetch;

/**
 * Ask the engine what it runs and check it is the model this page draws. The returned `session` has the one
 * method the page uses on an onnxruntime session, so the rest of the page does not know the difference.
 */
export async function connectEngine(
	url: string,
	expected: { layers: number; heads: number },
	fetchFn: Fetch = fetch
) {
	const res = await fetchFn(`${url}/v1/forward`);
	if (!res.ok) throw new Error(`the engine answered ${res.status}`);
	const info = (await res.json()) as EngineInfo;
	if (info.format !== ENGINE_FORMAT) throw new Error(`the engine speaks ${info.format}, this page ${ENGINE_FORMAT}`);
	if (info.layers !== expected.layers || info.heads !== expected.heads)
		throw new Error(`the engine runs a different model (${info.model}: ${info.layers} layers, ${info.heads} heads)`);
	const session = {
		async run(feeds: { input: { data: ArrayLike<bigint | number> } }) {
			const ids = Array.from(feeds.input.data, Number);
			if (ids.length > info.max_tokens) throw new Error(`the engine takes at most ${info.max_tokens} tokens`);
			let reply: Response;
			try {
				reply = await fetchFn(`${url}/v1/forward`, {
					method: 'POST',
					headers: { 'Content-Type': 'application/json' },
					body: JSON.stringify({ ids })
				});
			} catch {
				throw new Error('The local engine stopped answering: start it again, or add ?engine=browser to the address');
			}
			if (!reply.ok) throw new Error(`The local engine refused the pass (${reply.status})`);
			return unpack(await reply.arrayBuffer()).tensors;
		}
	};
	return { session, info };
}
