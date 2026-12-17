import { expect, test, type Page } from '@playwright/test';
import { readFileSync } from 'node:fs';

// Compute as you type. The real weights are 1.2 GB, so these tests answer the page's requests for the
// model with a stand-in graph that has the same input and outputs (see e2e/make_fake_model.py): it
// always predicts the token whose id is one more than the last token typed.

const graph = readFileSync(new URL('./fixtures/fake_forward_pass.onnx', import.meta.url));
const cors = { 'access-control-allow-origin': '*' };

const topCandidate = (page: Page) =>
	page.locator('.content-box.token-string .text-box').first().textContent().then((t) => t?.trim());
const runInfo = (page: Page) => page.locator('.run-info');
const tokensRun = async (page: Page) => Number((await runInfo(page).textContent())?.match(/(\d+) tokens/)?.[1]);

/** The top prediction once it has changed from `previous` (the list redraws a moment after a pass ends). */
async function predictionAfter(page: Page, previous: string | undefined) {
	await expect.poll(() => topCandidate(page)).not.toBe(previous);
	return topCandidate(page);
}

async function type(page: Page, text: string) {
	// click the visible part of the box: a long example scrolls, and its middle can sit under "Examples"
	await page.locator('.input-container').click({ position: { x: 150, y: 18 } });
	await page.keyboard.press('ControlOrMeta+a');
	await page.keyboard.type(text);
}

test.beforeEach(async ({ page }) => {
	await page.route('**/granite/onnx/forward_pass_q4.onnx', (r) =>
		r.fulfill({ body: graph, contentType: 'application/octet-stream', headers: cors }));
	await page.route('**/granite/onnx/forward_pass_q4.onnx.data', (r) =>
		r.fulfill({ body: Buffer.from([0]), contentType: 'application/octet-stream', headers: cors }));
	await page.goto('./');
	await expect(page.getByText('39 more identical')).toBeVisible({ timeout: 30_000 });
	await expect(page.getByText('model downloading')).toHaveCount(0, { timeout: 30_000 });
	await expect(page.getByText('The model could not be loaded')).toHaveCount(0);
});

test('typing runs the model after a pause, without pressing Generate', async ({ page }) => {
	const errors: string[] = [];
	page.on('pageerror', (e) => errors.push(String(e)));
	await expect(runInfo(page)).toHaveCount(0); // nothing has run yet: the page opens on a stored example

	const stored = await topCandidate(page);
	await type(page, 'The capital of Ghana');
	await expect(runInfo(page)).toContainText('updates as you type');
	const before = await tokensRun(page);
	const first = await predictionAfter(page, stored);
	expect(before).toBeGreaterThan(0);

	// one more word: more tokens, and the prediction follows the new last token
	await page.keyboard.type(' is');
	await expect.poll(() => tokensRun(page)).toBeGreaterThan(before);
	await expect.poll(() => topCandidate(page)).not.toBe(first);
	expect(errors).toEqual([]);
});

test('Generate still adds the predicted token and runs the longer text', async ({ page }) => {
	const stored = await topCandidate(page);
	await type(page, 'Will it rain in Accra');
	await expect(runInfo(page)).toContainText('tokens');
	const live = await predictionAfter(page, stored);
	const count = await tokensRun(page);
	await page.keyboard.press('Enter');
	// the predicted text is added to the box and the longer text is run (the stand-in's predicted
	// piece can split into more than one token when it is read back as text)
	await expect(page.locator('.input-container .text-box')).toContainText(live!);
	await expect.poll(() => tokensRun(page)).toBeGreaterThan(count);
	await expect.poll(() => topCandidate(page)).not.toBe(live);
});

test('fast typing does not pile up passes: the last text wins', async ({ page }) => {
	// what the finished text gives when it is typed in one go
	const stored = await topCandidate(page);
	await type(page, 'A b c d e f Kumasi');
	await expect(runInfo(page)).toContainText('tokens');
	const count = await tokensRun(page);
	const expected = await predictionAfter(page, stored);

	await type(page, 'Zebra');
	await expect.poll(() => topCandidate(page)).not.toBe(expected);
	// the same text again, key by key and faster than the pause: it must end on the same picture
	await type(page, 'A');
	await page.keyboard.type(' b c d e f', { delay: 20 });
	await page.keyboard.type(' Kumasi');
	await expect.poll(() => topCandidate(page)).toBe(expected);
	expect(await tokensRun(page)).toBe(count);
});

test('more than twelve words are not run while typing', async ({ page }) => {
	await type(page, 'one two three');
	await expect(runInfo(page)).toContainText('tokens');
	const count = await tokensRun(page);
	await page.keyboard.type(' four five six seven eight nine ten eleven twelve thirteen');
	await expect(page.getByText('You can enter up to 12 words.')).toBeVisible();
	await page.waitForTimeout(800);
	await page.keyboard.press('Backspace'); // still over the limit
	await page.waitForTimeout(600);
	await expect(page.getByText('You can enter up to 12 words.')).toBeVisible();
	// the picture still shows the last text that was run
	await page.keyboard.press('ControlOrMeta+a');
	await page.keyboard.type('one two three');
	await expect.poll(() => tokensRun(page)).toBe(count);
});
