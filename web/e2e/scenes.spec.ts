import { expect, test, type Page } from "@playwright/test";
import { readFileSync } from "node:fs";

// Expected values come from the recorded trace, so re-recording never breaks these tests.
const trace = JSON.parse(readFileSync(new URL("../../traces/accra-umbrella.json", import.meta.url), "utf8"));
const calls = trace.events.filter((e: any) => e.type === "model_call");
const first = calls[0];
const count = (seg: string) => first.input.tokens.filter((t: any) => t.segment === seg).length;
const toolReq = calls.find((c: any) => c.output.stop_reason === "tool_use");
const pctOf = (lp: number) => { const p = Math.exp(lp); return p >= 0.995 ? "99%+" : p < 0.1 ? `${(p * 100).toFixed(1)}%` : `${Math.round(p * 100)}%`; };

const SCENES = ["the-chat", "whats-sent", "tokens", "the-guess", "word-by-word", "tool-call", "the-answer", "layer-by-layer", "where-it-looked", "what-if", "your-turn", "no-memory", "context-window", "recap"];

function watchErrors(page: Page) {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("console", (m) => m.type() === "error" && errors.push(m.text()));
  return errors;
}

test("every scene renders without errors or sideways scrolling", async ({ page }) => {
  const errors = watchErrors(page);
  await page.goto("/");
  await expect(page.getByRole("heading", { level: 2 })).toHaveText("This is all you normally see");
  for (const id of SCENES) {
    await page.goto(`/#${id}`);
    await expect(page.locator(".vis .panel, .vis .phone").first()).toBeVisible();
    const overflow = await page.evaluate(() => document.documentElement.scrollWidth - innerWidth);
    expect(overflow, `${id} scrolls sideways`).toBeLessThanOrEqual(0);
  }
  expect(errors).toEqual([]);
});

test("numbers come from the trace", async ({ page }) => {
  await page.goto("/#whats-sent");
  await expect(page.locator(".stat b").nth(0)).toHaveText(String(count("user")));
  await expect(page.locator(".stat b").nth(1)).toHaveText(String(first.input.token_count));
  await expect(page.locator(".stat b").nth(2)).toHaveText(String(count("tools")));
});

test("keyboard and buttons move between scenes", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("button", { name: "Next" }).click();
  await expect(page).toHaveURL(/#whats-sent$/);
  await page.keyboard.press("ArrowRight");
  await expect(page).toHaveURL(/#tokens$/);
  await page.keyboard.press("ArrowLeft");
  await expect(page).toHaveURL(/#whats-sent$/);
});

test("under the hood shows the raw document and API request", async ({ page }) => {
  await page.goto("/#whats-sent");
  await page.getByRole("button", { name: "Under the hood" }).click();
  // the document's first characters are the chat template's opening marker, whatever the model family
  await expect(page.locator("pre.raw")).toContainText(first.input.text.slice(0, 20));
  await page.goto("/#the-chat");
  await expect(page.locator(".only-hood pre")).toContainText('"tools"');
});

test("the generator writes the tool call token by token", async ({ page }) => {
  await page.goto("/#word-by-word");
  for (let i = 0; i < 3; i++) await page.getByRole("button", { name: "One token" }).click();
  await expect(page.getByText(`3 of ${toolReq.output.steps.length} tokens written`)).toBeVisible();
  await page.locator(".chip.sel, .chip[style*='pointer']").first().click();
  await expect(page.locator(".bars .win .tk")).toHaveText("<tool_call>");
  await expect(page.locator(".bars .win .pv")).toHaveText(pctOf(toolReq.output.steps[0].logprob));
});

test("the guess responds to temperature and dice", async ({ page }) => {
  await page.goto("/#the-guess");
  await expect(page.locator(".bars .pv").first()).toHaveText(pctOf(toolReq.output.steps[0].top[0].logprob));
  await page.locator("#q-t").fill("0.1");
  await expect(page.locator(".bars .pv").first()).toHaveText("99%+");
  await page.getByRole("button", { name: "Roll the dice" }).click();
  await expect(page.locator(".note").last()).toContainText("Picked");
});

test("layer by layer shows a tower that settles on the chosen token", async ({ page }) => {
  await page.goto("/#layer-by-layer");
  await expect(page.locator(".tower .floor")).toHaveCount(trace.model.layers + 1);
  await expect(page.locator(".vis h3").nth(1)).toContainText("settles at layer");
  const answer = calls.find((c: any) => c.turn === 1 && c.output.stop_reason !== "tool_use");
  await page.locator(".chips.pick .chip").nth(1).click();
  await expect(page.locator(".vis h3").nth(1)).toContainText(`“${answer.output.steps[1].token.text}”`);
});

test("where it looked shows leave-one-out results for the umbrella decision", async ({ page }) => {
  await page.goto("/#where-it-looked");
  await expect(page.locator(".vis h3").nth(1)).toContainText("Writing");
  await expect(page.locator(".bars.loo > div").first()).toBeVisible();
  await expect(page.locator(".heatdoc .hot").first()).toBeVisible();
  await page.locator(".vis").getByRole("button", { name: "Where it looked" }).click();
  await expect(page.locator(".heatdoc .hot").first()).toBeVisible();
});

test("what if compares the original with the variants", async ({ page }) => {
  await page.goto("/#what-if");
  await expect(page.locator(".whatif .panel")).toHaveCount(3);
  await expect(page.locator(".whatif .panel.orig h3")).toHaveText("5% chance of rain");
});

test("your turn asks before downloading the model", async ({ page }) => {
  await page.goto("/#your-turn");
  await expect(page.getByRole("button", { name: "Load the model" })).toBeVisible();
  await expect(page.locator(".vis")).toContainText("Nothing you type leaves your browser");
});

test("layer by layer links to the forward pass with the answer so far", async ({ page }) => {
  await page.goto("/#layer-by-layer");
  await page.locator(".chips.pick .chip").nth(2).click();
  const href = await page.getByRole("link", { name: /forward pass/ }).getAttribute("href");
  const url = new URL(href!, "http://x/");
  expect(url.pathname).toMatch(/forward-pass\/$/);
  expect(url.searchParams.get("from")).toBe("layer-by-layer");
  const answer = calls.find((c: any) => c.turn === 1 && c.output.stop_reason !== "tool_use");
  const prefix = answer.output.steps.slice(0, 2).map((s: any) => s.token.text).join("").trim().split(/\s+/).slice(-12).join(" ");
  expect(url.searchParams.get("text")).toBe(prefix);
});

test("the trace explorer shows the timeline and what changed between model calls", async ({ page }) => {
  const errors = watchErrors(page);
  const second = calls[1];
  await page.goto(`/?view=explore&trace=accra-umbrella.json&event=${second.id}`);
  await expect(page.getByRole("heading", { name: "Trace explorer" })).toBeVisible();
  await expect(page.getByRole("list", { name: "Timeline" }).getByRole("button")).toHaveCount(trace.events.length);
  // the second call differs from the first by the tool call and its result: shown as added tokens
  await expect(page.getByRole("button", { name: `Changes since ${first.id}` })).toHaveAttribute("aria-pressed", "true");
  await expect(page.locator(".ex-doc .d-add").first()).toBeVisible();
  await page.getByRole("button", { name: "What it wrote" }).click();
  await expect(page.locator(".ex-detail .chips .chip")).toHaveCount(second.output.steps.length);
  expect(errors).toEqual([]);
});
