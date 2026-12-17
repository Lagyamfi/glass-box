import assert from 'node:assert/strict';
import { test } from 'node:test';
import { connectEngine, DEFAULT_ENGINE, ENGINE_FORMAT, parseEngineChoice, unpack, wantedEngine } from './engine.ts';

test('only this machine can be chosen as the engine', () => {
	assert.equal(parseEngineChoice('local'), DEFAULT_ENGINE);
	assert.equal(parseEngineChoice('http://127.0.0.1:9000'), 'http://127.0.0.1:9000');
	assert.equal(parseEngineChoice('http://localhost:9000/some/path'), 'http://localhost:9000');
	assert.equal(parseEngineChoice('browser'), 'browser');
	for (const bad of ['https://example.com', 'http://example.com:8765', 'http://127.0.0.1.example.com', 'https://127.0.0.1:8765',
		'http://user:pw@127.0.0.1:8765', 'javascript:alert(1)', 'nonsense', '', null])
		assert.equal(parseEngineChoice(bad), null, String(bad));
});

const memory = () => {
	const m = new Map<string, string>();
	return { getItem: (k: string) => m.get(k) ?? null, setItem: (k: string, v: string) => void m.set(k, v), removeItem: (k: string) => void m.delete(k) };
};

test('the choice is remembered until ?engine=browser', () => {
	const store = memory();
	assert.equal(wantedEngine('', store), null);
	assert.equal(wantedEngine('?engine=local', store), DEFAULT_ENGINE);
	assert.equal(wantedEngine('?text=hello', store), DEFAULT_ENGINE);
	assert.equal(wantedEngine('?engine=https://example.com', store), DEFAULT_ENGINE); // a bad link changes nothing
	assert.equal(wantedEngine('?engine=browser', store), null);
	assert.equal(wantedEngine('', store), null);
	assert.equal(wantedEngine('?engine=local', null), DEFAULT_ENGINE); // no storage at all
});

/** A reply laid out as pipeline/glassbox/forward.py packs it. */
function packed(tensors: { name: string; dims: number[]; values: number[] }[], format = ENGINE_FORMAT) {
	let at = 0;
	const list = tensors.map((t) => ({ name: t.name, dims: t.dims, offset: (at += t.values.length) - t.values.length, length: t.values.length }));
	let header = JSON.stringify({ format, ms: 12.5, tensors: list });
	header += ' '.repeat((4 - (header.length % 4)) % 4);
	const out = new ArrayBuffer(4 + header.length + at * 4);
	new DataView(out).setUint32(0, header.length, true);
	new Uint8Array(out, 4, header.length).set(new TextEncoder().encode(header));
	new Float32Array(out, 4 + header.length).set(tensors.flatMap((t) => t.values));
	return out;
}

test('a reply unpacks to named tensors, -inf included', () => {
	const { ms, tensors } = unpack(packed([
		{ name: 'final_logits', dims: [3], values: [0, 20, 0] },
		{ name: 'attn_masked', dims: [1, 1, 2, 2], values: [0, -Infinity, 0, 0] }
	]));
	assert.equal(ms, 12.5);
	assert.deepEqual([...tensors.final_logits.data], [0, 20, 0]);
	assert.deepEqual(tensors.attn_masked.dims, [1, 1, 2, 2]);
	assert.equal(tensors.attn_masked.data[1], -Infinity);
	assert.throws(() => unpack(packed([], 'something-else/9')));
});

const info = { format: ENGINE_FORMAT, model: 'm', layers: 40, heads: 16, vocab: 10, max_tokens: 4, runtime: 'onnxruntime', provider: 'cpu', threads: 2 };

test('connecting checks the model, and a pass posts the token ids', async () => {
	const calls: { url: string; body?: string }[] = [];
	const fakeFetch = (async (url: string, init?: RequestInit) => {
		calls.push({ url, body: init?.body as string | undefined });
		if (!init) return new Response(JSON.stringify(info));
		return new Response(packed([{ name: 'final_logits', dims: [2], values: [1, 2] }]));
	}) as typeof fetch;
	const { session } = await connectEngine(DEFAULT_ENGINE, { layers: 40, heads: 16 }, fakeFetch);
	const out = await session.run({ input: { data: new BigInt64Array([5n, 6n]) } });
	assert.deepEqual([...out.final_logits.data], [1, 2]);
	assert.deepEqual(calls.map((c) => c.url), [`${DEFAULT_ENGINE}/v1/forward`, `${DEFAULT_ENGINE}/v1/forward`]);
	assert.equal(calls[1].body, '{"ids":[5,6]}');
	await assert.rejects(session.run({ input: { data: [1, 2, 3, 4, 5] } }), /at most 4 tokens/);
	await assert.rejects(connectEngine(DEFAULT_ENGINE, { layers: 12, heads: 12 }, fakeFetch), /different model/);
});

test('an engine that is not there, or goes away, gives a plain error', async () => {
	const down = (async () => { throw new TypeError('Failed to fetch'); }) as typeof fetch;
	await assert.rejects(connectEngine(DEFAULT_ENGINE, { layers: 40, heads: 16 }, down));
	let up = true;
	const flaky = (async (_url: string, init?: RequestInit) => {
		if (!init) return new Response(JSON.stringify(info));
		if (!up) throw new TypeError('Failed to fetch');
		return new Response('no', { status: 422 });
	}) as typeof fetch;
	const { session } = await connectEngine(DEFAULT_ENGINE, { layers: 40, heads: 16 }, flaky);
	await assert.rejects(session.run({ input: { data: [1] } }), /refused the pass \(422\)/);
	up = false;
	await assert.rejects(session.run({ input: { data: [1] } }), /stopped answering/);
});
