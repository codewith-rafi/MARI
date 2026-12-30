import { readFile } from "node:fs/promises";
import { expect, test } from "@playwright/test";

test.beforeEach(({ page }) => {
  page.on("pageerror", (error) => expect(error).toBeNull());
});

test("every page says that the data are samples", async ({ page }) => {
  for (const path of ["/", "/runs", "/runs/sample-answered", "/papers", "/papers/SAMPLEA", "/graph?entity=model:samplenet-a", "/compare?a=sample-answered&b=sample-baseline", "/experiments"]) {
    await page.goto(path);
    await expect(page.getByRole("note").filter({ hasText: "SAMPLE DATA" })).toBeVisible();
    await expect(page.locator(".sample-mark")).toBeAttached();
    await expect(page.locator("h1")).toBeVisible();
    await expect(page).toHaveTitle(/^\[SAMPLE\]/);
  }
});

test("a citation opens the PDF at the cited passage and marks the words", async ({ page }) => {
  await page.goto("/runs/sample-answered");
  await page.locator(".claim", { hasText: "not validated on outside data" }).locator(".cite").click();
  await expect(page.locator(".pdf-page")).toHaveText("Page 2 of 2");
  const region = page.locator(".cited-region");
  await expect(region).toBeInViewport();
  await expect.poll(() => page.evaluate(() => [...(CSS.highlights.get("quote") ?? [])].map(String))).toEqual(["External validation was not performed"]);
  // A figure and a table open at their own place, and Back returns to the passage.
  await page.locator(".claim", { hasText: "In the bar chart" }).locator(".cite").click();
  await expect(page.locator(".evidence")).toContainText("The paper's text gives a different value");
  await expect(page.locator(".pdf-page")).toHaveText("Page 1 of 2");
  await expect(region).toBeInViewport();
  await page.goBack();
  await expect(page.locator(".pdf-page")).toHaveText("Page 2 of 2");
});

test("ask, follow, review and approve", async ({ page }) => {
  await page.goto("/?speed=20");
  await page.getByLabel("What do you want to know").fill("What do the sample models do?");
  await page.getByLabel("Let me review").check();
  await page.getByRole("button", { name: "Ask", exact: true }).click();
  await expect(page.getByRole("heading", { name: "What do the sample models do?" })).toBeVisible();
  await expect(page.getByRole("heading", { name: "Your review" })).toBeVisible({ timeout: 15_000 });
  await page.getByRole("tab", { name: "Answer" }).click();
  await page.getByRole("button", { name: "Use suggested wording" }).click();
  await page.locator(".claim", { hasText: "In the bar chart" }).getByRole("button", { name: "Remove" }).click();
  await expect(page.locator(".review")).toContainText("2 statements changed");
  await page.getByRole("button", { name: "Approve with changes" }).click();
  await expect(page.locator(".run-head .status")).toHaveText("Completed");
  await expect(page.getByText("In the bar chart")).toHaveCount(0);
  await expect(page.getByText("SampleNet-B reported a higher F1 score")).toBeVisible();
  await expect(page.locator(".caveats")).toContainText("2 drafted statements were left out");
});

test("the step history of a finished run has every step once", async ({ page }) => {
  await page.goto("/runs/sample-answered?tab=activity");
  await expect(page.locator(".step-finished")).toHaveCount(8);
  await page.waitForTimeout(500);
  await expect(page.locator(".step")).toHaveCount(8);
});

test("saved files say that they are samples", async ({ page }) => {
  await page.goto("/runs/sample-answered");
  const [markdown] = await Promise.all([page.waitForEvent("download"), page.getByRole("button", { name: "Save as Markdown" }).click()]);
  expect(markdown.suggestedFilename()).toMatch(/^SAMPLE-/);
  expect(await readFile(await markdown.path(), "utf8")).toMatch(/^> \*\*SAMPLE DATA[^]*Status: Completed/);
});

test("an answer without enough evidence says so", async ({ page }) => {
  await page.goto("/runs/sample-abstained");
  await expect(page.getByRole("heading", { name: "The available papers do not provide enough evidence" })).toBeVisible();
  await page.goto("/runs/sample-baseline");
  await expect(page.getByText("This answer has no sources")).toBeVisible();
});

test("what was not confirmed or not checked is visible without a click", async ({ page }) => {
  await page.goto("/runs/sample-answered");
  await expect(page.locator(".trust")).toContainText("1 not checked");
  await expect(page.locator(".trust")).toContainText("1 read from the image, not confirmed");
  await expect(page.locator(".claim", { hasText: "0.57" })).toContainText("read from the image, not confirmed");
  await expect(page.locator(".claim", { hasText: "1.5 seconds" })).toContainText("Not checked");
  const caveats = page.locator(".caveats");
  await expect(caveats).toContainText("1 drafted statement was left out");
  await expect(caveats).toContainText("was not searched");
  await page.getByRole("tab", { name: "Comparison" }).click();
  await expect(caveats).toBeVisible();
  await expect(page.getByRole("cell", { name: "0.57" })).toContainText("read from the image, not confirmed");
  await expect(page.getByRole("cell", { name: "removed: not supported" })).toBeVisible();
  await page.goto("/compare?a=sample-answered&b=sample-abstained");
  await expect(page.getByRole("row", { name: /^Checked/ })).toContainText("1 not checked");
});

test("nothing is wider than a phone", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  for (const path of ["/", "/runs/sample-review", "/runs/sample-answered?tab=comparison", "/runs/sample-answered?tab=activity", "/papers/SAMPLEA", "/graph?entity=model:samplenet-a", "/compare?a=sample-answered&b=sample-baseline", "/experiments"]) {
    await page.goto(path);
    await expect(page.locator("h1")).toBeVisible();
    expect(await page.evaluate(() => document.documentElement.scrollWidth - innerWidth), path).toBeLessThanOrEqual(0);
  }
});
