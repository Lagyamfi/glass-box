import { expect, test, type Page } from '@playwright/test';
import { readFileSync } from 'node:fs';
import { ENGINE_PORT } from '../playwright.config';

// The forward pass on a local engine (?engine=...). The engine here is the real server
// (python -m glassbox.serve.local, started by playwright.config.ts) running the stand-in graph of
// e2e/make_fake_model.py, so these tests cover the page, the server and the bytes between them.

const ENGINE = `http://127.0.0.1:${ENGINE_PORT}`;
const graph = readFileSync(new URL('./fixtures/fake_forward_pass.onnx', import.meta.url));
const cors = { 'access-control-allow-origin': '*' };

const runInfo = (page: Page) => page.locator('.run-info');
const topCandidate = (page: Page) =>
	page.locator('.content-box.token-string .text-box').first().textContent().then((t) => t?.trim());

async function type(page: Page, text: string) {
	await page.locator('.input-container').click({ position: { x: 150, y: 18 } });
	await page.keyboard.press('ControlOrMeta+a');
	await page.keyboard.type(text);
}

/** Open the page and wait until a model (engine or browser) is ready. Returns what was downloaded and posted. */
async function open(page: Page, query: string, { weightsDelay = 0 } = {}) {
	const seen = { weights: 0, passes: [] as number[][] };
	await page.route('**/granite/onnx/forward_pass_q4.onnx', (r) =>
		r.fulfill({ body: graph, contentType: 'application/octet-stream', headers: cors }));
	await page.route('**/granite/onnx/forward_pass_q4.onnx.data', async (r) => {
		if (r.request().method() === 'GET') seen.weights++;
		if (weightsDelay) await new Promise((done) => setTimeout(done, weightsDelay));
		await r.fulfill({ body: Buffer.from([0]), contentType: 'application/octet-stream', headers: cors });
	});
	page.on('request', (r) => {
		if (r.method() === 'POST' && r.url().endsWith('/v1/forward')) seen.passes.push(r.postDataJSON().ids);
	});
	await page.goto(`./${query}`);
	await expect(page.getByText('39 more identical')).toBeVisible({ timeout: 30_000 });
	return seen;
}
const ready = (page: Page) => expect(page.getByText('model downloading')).toHaveCount(0, { timeout: 30_000 });

test('with ?engine= the passes run on the engine and no model is downloaded', async ({ page }) => {
	const errors: string[] = [];
	page.on('pageerror', (e) => errors.push(String(e)));
	const seen = await open(page, `?engine=${ENGINE}`);
	await ready(page);
	const stored = await topCandidate(page);

	await type(page, 'The capital of Ghana');
	await expect(runInfo(page)).toContainText('on the local engine · updates as you type');
	await expect.poll(() => topCandidate(page)).not.toBe(stored);
	const first = await topCandidate(page);
	expect(seen.passes).toHaveLength(1);
	expect(seen.passes[0].length).toBeGreaterThan(0);

	await page.keyboard.type(' is');
	await expect.poll(() => seen.passes.length).toBe(2);
	expect(seen.passes[1].slice(0, seen.passes[0].length)).toEqual(seen.passes[0]); // same text, one word more
	await expect.poll(() => topCandidate(page)).not.toBe(first);

	// Generate goes to the engine too
	await page.keyboard.press('Enter');
	await expect.poll(() => seen.passes.length).toBe(3);
	expect(seen.weights).toBe(0);
	expect(errors).toEqual([]);
});

test('the engine gives the same picture as the model in the browser', async ({ page, browser }) => {
	await open(page, `?engine=${ENGINE}`);
	await ready(page);
	const stored = await topCandidate(page);
	await type(page, 'Kumasi is a city');
	await expect(runInfo(page)).toContainText('on the local engine');
	await expect.poll(() => topCandidate(page)).not.toBe(stored);

	const other = await (await browser.newContext({ viewport: { width: 1440, height: 900 } })).newPage();
	await open(other, '');
	await ready(other);
	await type(other, 'Kumasi is a city');
	await expect(runInfo(other)).toContainText('on your processor');
	await expect.poll(() => topCandidate(other)).not.toBe(stored);

	const picture = (p: Page) =>
		p.evaluate(() => ({
			candidates: [...document.querySelectorAll('.content-box.token-string .text-box')].map((e) => e.textContent!.trim()),
			tokens: document.querySelector('.run-info')!.textContent!.match(/(\d+) tokens/)![1]
		}));
	expect(await picture(page)).toEqual(await picture(other));
});

test('the choice is remembered, and ?engine=browser goes back to the browser', async ({ page }) => {
	let seen = await open(page, `?engine=${ENGINE}`);
	await ready(page);
	seen = await open(page, ''); // a later visit, nothing in the address
	await ready(page);
	await type(page, 'one two');
	await expect(runInfo(page)).toContainText('on the local engine');
	expect(seen.weights).toBe(0);

	await page.unrouteAll();
	seen = await open(page, '?engine=browser');
	await ready(page);
	await type(page, 'one two');
	await expect(runInfo(page)).toContainText('on your processor');
	expect(seen.weights).toBe(1);
	expect(seen.passes).toHaveLength(0);
});

test('when no engine answers, the page says so and runs the model in the browser', async ({ page }) => {
	const seen = await open(page, '?engine=http://127.0.0.1:8799', { weightsDelay: 2500 });
	await expect(page.getByText('No local engine at 127.0.0.1:8799, so the model runs in your browser')).toBeVisible();
	await ready(page);
	await type(page, 'one two');
	await expect(runInfo(page)).toContainText('on your processor');
	expect(seen.weights).toBe(1);
});

test('an engine that stops answering is reported, and typing picks up again when it is back', async ({ page }) => {
	await open(page, `?engine=${ENGINE}`);
	await ready(page);
	await type(page, 'one two');
	await expect(runInfo(page)).toContainText('on the local engine');

	await page.route(`${ENGINE}/v1/forward`, (r) => r.abort('connectionrefused'));
	await page.keyboard.type(' three');
	await expect(page.locator('.run-error')).toContainText('The local engine stopped answering');

	await page.unroute(`${ENGINE}/v1/forward`);
	await page.keyboard.type(' four');
	await expect(runInfo(page)).toContainText('on the local engine');
	await expect(page.locator('.run-error')).toHaveCount(0);
});

test('a link cannot point the page at a server elsewhere', async ({ page }) => {
	const elsewhere: string[] = [];
	page.on('request', (r) => { if (new URL(r.url()).hostname.endsWith('example.com')) elsewhere.push(r.url()); });
	const seen = await open(page, '?engine=https://example.com');
	await ready(page);
	await type(page, 'one two');
	await expect(runInfo(page)).toContainText('on your processor');
	expect(elsewhere).toEqual([]);
	expect(seen.passes).toHaveLength(0);
});
