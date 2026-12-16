import { expect, test, type Page } from '@playwright/test';

// The fixture model folder has a tokenizer but no weights (see playwright.config.ts), so the page
// runs on its stored examples and must say that the model could not be loaded.

function collectErrors(page: Page) {
	const errors: string[] = [];
	page.on('pageerror', (e) => errors.push(String(e)));
	return errors;
}

/** The first candidate in the probability list (rank 0). */
const topCandidate = (page: Page) =>
	page.locator('.content-box.token-string .text-box').first().textContent().then((t) => t?.trim());

test.beforeEach(async ({ page }) => {
	await page.goto('./');
	await expect(page.getByText('39 more identical')).toBeVisible({ timeout: 30_000 });
});

test('starts on the first example with Granite sizes', async ({ page }) => {
	const errors = collectErrors(page);
	await expect(page.getByText('Head 1 of 16').first()).toBeVisible();
	await expect(page.getByText('The model could not be loaded')).toBeVisible({ timeout: 30_000 });
	expect(await topCandidate(page)).toBe('umbrella');
	expect(errors).toEqual([]);
});

test('switching example redraws the prediction', async ({ page }) => {
	const errors = collectErrors(page);
	await page.getByRole('button', { name: 'Examples' }).click();
	await page.getByText('The capital of Ghana is').click();
	await expect.poll(() => topCandidate(page), { timeout: 15_000 }).toBe('Acc');
	expect(errors).toEqual([]);
});

test('the diagram shows Granite parts', async ({ page }) => {
	// embedding: scaled by 12, no positional encoding
	await page.locator('.step.embedding .title').click();
	await expect(page.locator('.embedding-scale .scale-val').first()).toHaveText('12');
	await expect(page.locator('.step.embedding').getByText('Positional')).toHaveCount(0);
	await page.locator('.step.embedding .title').click();
	// attention: RoPE marks and shared key/value heads
	await expect(page.locator('.head-block .rope-mark').first()).toBeAttached();
	await expect(page.getByText('shared by heads 1–4').first()).toBeAttached();
	// block: RMSNorm and the residual scale instead of dropout
	await expect(page.getByText('RMSNorm').first()).toBeAttached();
	await expect(page.getByText('× 0.22').first()).toBeAttached();
	await expect(page.locator('.operation-col.dropout')).toHaveCount(0);
});

test('the top bar links to the rest of the site and back to where the visitor came from', async ({ page }) => {
	const nav = page.getByRole('navigation', { name: 'Glass Box' });
	const target = (name: string | RegExp) => nav.getByRole('link', { name }).evaluate((a: HTMLAnchorElement) => new URL(a.href).pathname + new URL(a.href).search + new URL(a.href).hash);
	expect(await target('Glass Box')).toBe('/glass-box/');
	expect(await target('Story')).toBe('/glass-box/?view=story');
	expect(await target('Runs')).toBe('/glass-box/#runs');
	await expect(nav.getByRole('link', { name: /Back/ })).toHaveCount(0);
	// with a way back shown, the other links give their room to the controls on this screen size
	await page.goto('./?from=layer-by-layer');
	await expect(nav.getByRole('link', { name: 'Glass Box' })).toBeVisible();
	expect(await target(/Back to the story/)).toBe('/glass-box/?view=story#layer-by-layer');
	await page.goto('./?from=run');
	expect(await target(/Back to the run/)).toBe('/glass-box/#runs');
});
