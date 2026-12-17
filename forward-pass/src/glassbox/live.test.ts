// Run with: node --test src/glassbox/live.test.ts
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { canFollowTyping, formatMs, latestOnly, LIVE_LIMIT_MS } from './live.ts';

const gate = () => {
	let open!: () => void;
	const done = new Promise<void>((r) => (open = r));
	return { done, open };
};

test('while a pass runs, only the newest text waits', async () => {
	const ran: string[] = [];
	const gates = [gate(), gate(), gate()];
	let n = 0;
	const submit = latestOnly<string>(async (text) => {
		ran.push(text);
		await gates[n++].done;
	});
	const first = submit('W');
	void submit('Wi');
	void submit('Wil');
	void submit('Will'); // replaces 'Wi' and 'Wil', which never run
	gates[0].open();
	gates[1].open();
	await first;
	assert.deepEqual(ran, ['W', 'Will']);
});

test('two passes never overlap', async () => {
	let active = 0;
	let most = 0;
	const submit = latestOnly<number>(async () => {
		most = Math.max(most, ++active);
		await new Promise((r) => setTimeout(r, 5));
		active--;
	});
	const first = submit(1);
	for (let i = 2; i < 6; i++) void submit(i);
	await first;
	assert.equal(most, 1);
});

test('a failed pass does not block the next one', async () => {
	const ran: number[] = [];
	const submit = latestOnly<number>(async (k) => {
		ran.push(k);
		if (k === 1) throw new Error('boom');
	});
	const error = console.error;
	console.error = () => {};
	try {
		await submit(1);
		await submit(2);
	} finally {
		console.error = error;
	}
	assert.deepEqual(ran, [1, 2]);
});

test('typing is followed until two passes show the machine is too slow', () => {
	assert.equal(canFollowTyping(null), true);
	assert.equal(canFollowTyping({ ms: 9000, tokens: 5, runs: 1 }), true); // the first pass also compiles
	assert.equal(canFollowTyping({ ms: LIVE_LIMIT_MS + 1, tokens: 5, runs: 2 }), false);
	assert.equal(canFollowTyping({ ms: 180, tokens: 12, runs: 7 }), true);
});

test('times read as milliseconds or seconds', () => {
	assert.equal(formatMs(182.4), '182 ms');
	assert.equal(formatMs(6970), '7.0 s');
});
