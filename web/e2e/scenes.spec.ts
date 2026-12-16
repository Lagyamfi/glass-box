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
  await page.goto("/?view=story");
  await expect(page.getByRole("heading", { level: 2 })).toHaveText("This is all you normally see");
  for (const id of SCENES) {
    await page.goto(`/#${id}`); // the address from before the home page existed still opens the step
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
  await page.goto("/?view=story");
  await page.getByRole("button", { name: "Next" }).click();
  await expect(page).toHaveURL(/#whats-sent$/);
  await page.keyboard.press("ArrowRight");
  await expect(page).toHaveURL(/#tokens$/);
  await page.keyboard.press("ArrowLeft");
  await expect(page).toHaveURL(/#whats-sent$/);
});

test("under the hood shows the raw document and API request", async ({ page }) => {
  await page.goto("/#whats-sent");
  await expect(page.getByRole("button", { name: "Technical" })).toHaveAttribute("aria-pressed", "true"); // the default
  await page.getByRole("button", { name: "Plain" }).click();
  await expect(page.locator("pre.raw")).toBeHidden();
  await page.getByRole("button", { name: "Technical" }).click();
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

test("the story is grouped in chapters and links to real runs", async ({ page }) => {
  await page.goto("/?view=story");
  await page.getByRole("tab", { name: /The app’s loop/ }).click();
  await expect(page).toHaveURL(/view=story#tool-call$/);
  await expect(page.getByRole("navigation", { name: "Steps in this chapter" }).getByRole("button")).toHaveCount(4);
  await page.getByRole("link", { name: /served over MCP/ }).click();
  await expect(page).toHaveURL(/view=run&trace=mcp-weather\.json&event=d1/);
  await expect(page.getByRole("heading", { level: 1 })).toHaveText(read("mcp-weather").title);
  await page.goBack();
  await expect(page.getByRole("heading", { level: 2 })).toBeVisible();
  await expect(page).toHaveURL(/view=story#tool-call$/);
});

/* ---- home ------------------------------------------------------------------------------------- */

const read = (name: string) => JSON.parse(readFileSync(new URL(`../../traces/${name}.json`, import.meta.url), "utf8"));
const index = read("index").traces as any[];
const bases = index.filter((e) => !e.variant);

test("home offers the three ways in and every recorded run", async ({ page }) => {
  const errors = watchErrors(page);
  await page.goto("/");
  await expect(page.locator(".door")).toHaveCount(3);
  await expect(page.locator(".card")).toHaveCount(bases.length);
  for (const b of bases) await expect(page.locator(".card", { hasText: b.title })).toContainText(b.notice);
  // a topic filter narrows the runs
  await page.getByRole("group", { name: "Topic" }).getByRole("button", { name: /Memory/ }).click();
  await expect(page.locator(".card")).toHaveCount(bases.filter((b) => b.topic === "memory").length);
  await page.locator(".card").first().getByRole("link", { name: /Open/ }).click();
  await expect(page).toHaveURL(/view=run&trace=memory-kumasi\.json/);
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - innerWidth);
  expect(overflow).toBeLessThanOrEqual(0);
  expect(errors).toEqual([]);
});

test("the top bar reaches every part of the site from every page", async ({ page }) => {
  for (const url of ["/", "/?view=story", "/?view=run&trace=accra-umbrella.json"]) {
    await page.goto(url);
    const bar = page.getByRole("navigation", { name: "Glass Box" });
    await expect(bar.getByRole("link", { name: "Story" })).toHaveAttribute("href", /view=story/);
    await expect(bar.getByRole("link", { name: "Runs" })).toHaveAttribute("href", /#runs$/);
    await expect(bar.getByRole("link", { name: "Forward pass" })).toHaveAttribute("href", /forward-pass\/$/);
    await expect(bar.getByText("Model: Granite 4.0 1B")).toBeVisible();
  }
  await page.getByRole("navigation", { name: "Glass Box" }).getByRole("link", { name: "Glass Box" }).click();
  await expect(page.locator(".door")).toHaveCount(3);
});

/* ---- run page --------------------------------------------------------------------------------- */

test("a run page shows the setup, what to notice, and every step", async ({ page }) => {
  const errors = watchErrors(page);
  const t = read("trip-compaction");
  await page.goto("/?view=run&trace=trip-compaction.json");
  await expect(page.getByRole("heading", { level: 1 })).toHaveText(t.title);
  await expect(page.locator(".setup")).toContainText(`${t.harness.context.budget} tokens`);
  await expect(page.locator(".setup .code a").first()).toHaveAttribute("href", new RegExp(`/blob/${t.provenance.commit}/pipeline/glassbox/harness/context\\.py$`));
  await expect(page.locator(".cmd")).toContainText("python -m glassbox.record scenarios/trip-compaction.json");
  await expect(page.locator(".notice li")).toHaveCount(t.notice.length);
  await expect(page.locator(".howoften")).toContainText("has not been measured yet");
  await expect(page.getByRole("navigation", { name: "Every step of the run" }).locator(".ex-ev")).toHaveCount(t.events.length);
  // with no event in the address, the first thing to notice is selected
  await expect(page.locator(".ex-detail h3").first()).toHaveText("Context compacted");
  // a notice line jumps to its event, and the address follows
  await page.locator(".notice li").nth(2).getByRole("link").click();
  await expect(page).toHaveURL(new RegExp(`event=${t.notice[2].event}`));
  await expect(page.locator(".ex-detail .ptitle small")).toContainText(t.notice[2].event);
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - innerWidth);
  expect(overflow).toBeLessThanOrEqual(0);
  expect(errors).toEqual([]);
});

test("changes between model calls are shown by message, with the exact tokens on request", async ({ page }) => {
  const t = read("trip-compaction");
  const after = t.events.find((e: any) => e.id === "m5"); // the first call after compaction
  await page.goto("/?view=run&trace=trip-compaction.json&event=m5&tab=changes");
  await expect(page.getByRole("button", { name: "Changes since m3" })).toHaveAttribute("aria-pressed", "true");
  await expect(page.locator(".mb-add").first()).toContainText("Summary, added by the app");
  await expect(page.locator(".mb-del").first()).toContainText("User message");
  await expect(page.locator(".mb-same")).toHaveCount(1); // only the instructions survive
  await page.getByRole("button", { name: "Exact tokens" }).click();
  await expect(page.locator(".ex-doc .d-add").first()).toBeVisible();
  await page.getByRole("button", { name: "What it wrote" }).click();
  await expect(page).toHaveURL(/tab=output/);
  await expect(page.locator(".ex-detail .chips .chip")).toHaveCount(after.output.steps.length);
  // no internals were recorded for this run: the tab says so instead of showing nothing
  await expect(page.getByRole("button", { name: "Inside the model" })).toBeDisabled();
  await expect(page.locator(".ex-detail")).toContainText("not recorded for this run");
});

test("text the app injected is labelled as the app’s", async ({ page }) => {
  await page.goto("/?view=run&trace=memory-kumasi.json&event=m3&tab=document");
  await expect(page.locator(".ex-detail .legend")).toContainText("Saved memories, added by the app");
  await expect(page.locator(".ex-doc span[style*='c-memory']").first()).toContainText("Kumasi");
});

test("a run is compared with its what-if variants over the turns they share", async ({ page }) => {
  const variants = index.filter((e) => e.variant?.of === "accra-umbrella");
  await page.goto("/?view=run&trace=accra-umbrella.json");
  await expect(page.locator(".compare article")).toHaveCount(1 + variants.length);
  const firstAnswer = trace.events.find((e: any) => e.type === "assistant_message").text.trim();
  await expect(page.locator(".compare article.here blockquote")).toContainText(firstAnswer);
  await expect(page.locator(".compare article.here")).toContainText("1 more turn");
  await page.locator(".compare article").nth(1).getByRole("link", { name: /Open this run/ }).click();
  await expect(page).toHaveURL(new RegExp(`trace=${variants[0].path.replace(".", "\\.")}`));
  await expect(page.locator(".runhead .whatif")).toContainText(variants[0].variant.change);
});

test("inside the model is a tab on the model call it belongs to", async ({ page }) => {
  const errors = watchErrors(page);
  const answer = calls.find((c: any) => c.turn === 1 && c.output.stop_reason !== "tool_use");
  await page.goto(`/?view=run&trace=accra-umbrella.json&event=${answer.id}&tab=inside`);
  await expect(page.getByRole("button", { name: "Inside the model" })).toHaveAttribute("aria-pressed", "true");
  await expect(page.locator(".inside2 .tower .floor").first()).toBeVisible();
  await expect(page.locator(".inside2 .bars.loo > div")).toHaveCount(6);
  await expect(page.locator(".inside2")).toContainText("Limits:");
  await page.getByRole("button", { name: "Show every layer" }).click();
  await expect(page.locator(".inside2 .tower .floor")).toHaveCount(trace.model.layers + 1);
  await expect(page.getByRole("link", { name: /forward pass →/ })).toHaveAttribute("href", /from=run/);
  expect(errors).toEqual([]);
});

test("old explorer links still open the run", async ({ page }) => {
  await page.goto(`/?view=explore&trace=accra-umbrella.json&event=${calls[1].id}`);
  await expect(page.getByRole("heading", { level: 1 })).toHaveText(trace.title);
  await expect(page.getByRole("button", { name: `Changes since ${first.id}` })).toHaveAttribute("aria-pressed", "true");
});

test("a trace file from your own computer opens as a run", async ({ page }) => {
  const errors = watchErrors(page);
  const t = read("mcp-weather");
  await page.goto("/");
  await page.locator("input[type=file]").first().setInputFiles(new URL("../../traces/mcp-weather.json", import.meta.url).pathname);
  await expect(page).toHaveURL(/view=run&trace=local/);
  await expect(page.getByRole("heading", { level: 1 })).toHaveText(t.title);
  await expect(page.getByRole("navigation", { name: "Every step of the run" }).locator(".ex-ev")).toHaveCount(t.events.length);
  await expect(page.locator(".compare")).toHaveCount(0);
  expect(errors).toEqual([]);
  // the file lives only in this tab: after a reload the page says so
  await page.reload();
  await expect(page.getByRole("alert")).toContainText("Open the file again");
  // and a file that is not a trace is refused with a reason
  await page.goto("/");
  await page.locator("input[type=file]").first().setInputFiles({ name: "notes.json", mimeType: "application/json", buffer: Buffer.from('{"hello": 1}') });
  await expect(page.getByRole("alert")).toContainText("not a Glass Box trace");
  await expect(page).not.toHaveURL(/view=run/);
});
