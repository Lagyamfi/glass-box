import { expect, test, type Page } from "@playwright/test";

const SCENES = ["the-chat", "whats-sent", "tokens", "the-guess", "word-by-word", "tool-call", "the-answer", "no-memory", "context-window", "recap"];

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
  await expect(page.locator(".stat b").nth(0)).toHaveText("14");
  await expect(page.locator(".stat b").nth(1)).toHaveText("257");
  await expect(page.locator(".stat b").nth(2)).toHaveText("177");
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
  await expect(page.locator("pre.raw")).toContainText("<|im_start|>system");
  await page.goto("/#the-chat");
  await expect(page.locator(".only-hood pre")).toContainText('"tools"');
});

test("the generator writes the tool call token by token", async ({ page }) => {
  await page.goto("/#word-by-word");
  for (let i = 0; i < 3; i++) await page.getByRole("button", { name: "One token" }).click();
  await expect(page.getByText("3 of 38 tokens written")).toBeVisible();
  await page.locator(".chip.sel, .chip[style*='pointer']").first().click();
  await expect(page.locator(".bars .win .tk")).toHaveText("<tool_call>");
  await expect(page.locator(".bars .win .pv")).toHaveText("67%");
});

test("the guess responds to temperature and dice", async ({ page }) => {
  await page.goto("/#the-guess");
  await expect(page.locator(".bars .pv").first()).toHaveText("67%");
  await page.locator("#q-t").fill("0.1");
  await expect(page.locator(".bars .pv").first()).toHaveText("99%+");
  await page.getByRole("button", { name: "Roll the dice" }).click();
  await expect(page.locator(".note").last()).toContainText("Picked");
});
