import { expect, type Page, test } from "@playwright/test";

/** The production build in front of the real API. The agents are scripted; everything else is the shipped code. */
test.beforeEach(async ({ page }) => {
  page.on("pageerror", (error) => expect(error).toBeNull());
  await page.goto("/");
  await page.getByRole("textbox", { name: "Access token" }).fill("sample-token");
  await page.getByRole("button", { name: "Continue" }).click();
  await expect(page.getByRole("heading", { name: "Recent answers" })).toBeVisible();
  await expect(page.locator(".runs li").first()).toBeVisible();
});

test("the build has no sample mode", async ({ page }) => {
  await expect(page.locator(".sample-banner")).toHaveCount(0);
  await expect(page.locator(".health")).toContainText("2 of 4 services down");
  // Nothing to fetch either: the server answers with the app's own page, not with a sample paper.
  expect((await page.request.get("/sample/SAMPLEA.pdf")).headers()["content-type"]).toContain("text/html");
});

test("a run survives a dropped stream and a review", async ({ page }) => {
  await page.getByLabel("What do you want to know").fill("What do the sample models do?");
  await page.getByLabel("Let me review").check();
  await page.getByRole("button", { name: "Ask", exact: true }).click();
  await expect(page.getByText("The live connection dropped")).toBeVisible();
  await expect(page.getByRole("heading", { name: "Your review" })).toBeVisible({ timeout: 15_000 });
  await page.getByRole("tab", { name: "How it was made" }).click();
  // Every step arrived once, although the stream was cut in the middle.
  await expect(page.locator(".step")).toHaveCount(8);
  await expect(page.locator(".step-finished")).toHaveCount(8);
  await page.getByRole("tab", { name: "Answer" }).click();
  await page.getByRole("button", { name: "Use suggested wording" }).click();
  await page.getByRole("button", { name: "Approve with changes" }).click();
  await expect(page.locator(".run-head .status")).toHaveText("Completed");
  await expect(page.getByText("SampleNet-B reported a higher F1 score")).toBeVisible();
});

test("PDF, crops, evidence and parsed blocks come from the API", async ({ page }) => {
  await page.goto("/papers/SAMPLEB?el=SAMPLEB-fig-2");
  await expect(page.locator(".cited-region")).toBeInViewport();
  await expect(page.locator("img.crop").first()).toBeVisible();
  await page.getByRole("button", { name: "Parsed blocks" }).click();
  await page.locator(".block-heading").first().click();
  await expect(page.locator(".pdf-parsed")).toContainText("Abstract");
  await page.goto("/graph");
  await page.getByRole("searchbox", { name: "Name" }).fill("samplenet");
  await page.getByRole("button", { name: "Search" }).click();
  await page.getByRole("link", { name: "SampleNet-B" }).click();
  await page.getByRole("row", { name: /^reports/ }).getByRole("link").click();
  await expect(page.getByRole("heading", { name: "Cited passage" })).toBeVisible();
  await expect.poll(() => page.evaluate(() => [...(CSS.highlights.get("quote") ?? [])].length)).toBe(1);
});

test("a missing run is explained", async ({ page }) => {
  await page.goto("/runs/nothing");
  await expect(page.getByText("There is no run 'nothing'.")).toBeVisible();
});

test("a rejected answer cannot pass for an approved one", async ({ page }) => {
  await page.goto("/runs/sample-review");
  await page.getByRole("button", { name: "Reject", exact: true }).click();
  await page.getByRole("button", { name: "Reject and end the run" }).click();
  await expect(page.locator(".run-head .status")).toHaveText("Cancelled");
  await expect(page.getByText("This answer was rejected in review.")).toBeVisible();
  await page.getByRole("tab", { name: "How it was made" }).click();
  await expect(page.getByText("Review:")).toHaveCount(0);
});

/** A run of its own that waits for review, so that the tests do not disturb each other. */
async function waitingRun(page: Page) {
  const call = async (path: string, data?: object) => {
    const response = await page.request.fetch(`/api/runs${path}`, { method: data ? "POST" : "GET", data, headers: { Authorization: "Bearer sample-token" } });
    expect(response.ok()).toBe(true);
    return response.json();
  };
  const { run_id: id } = await call("", { question: "What do the sample models do?", experiment_id: "E6", require_review: true });
  await expect.poll(async () => (await call(`/${id}`)).status).toBe("awaiting_review");
  return { id, review: (data: object) => call(`/${id}/review`, data) };
}

test("changes to an old draft are not applied to a new one", async ({ page }) => {
  const run = await waitingRun(page);
  await page.goto(`/runs/${run.id}`);
  const claims = page.locator(".claim");
  await claims.first().getByRole("button", { name: "Reword" }).click();
  await claims.first().getByRole("textbox").fill("My wording for the old draft");
  await claims.nth(1).getByRole("button", { name: "Remove" }).click();
  // Somebody sends the same answer back in another tab. The new draft uses the same claim ids.
  await run.review({ action: "revise", comment: "again", edits: [], draft_version: 1 });
  await expect(page.getByText("2 changes of yours belonged to the earlier version and were not used.")).toBeVisible();
  await expect(page.locator(".note")).toContainText(["My wording for the old draft"]);
  await expect(claims.first().getByRole("textbox")).toHaveCount(0);
  await expect(page.locator(".review")).toContainText("No statement changed");
  const [request] = await Promise.all([page.waitForRequest("**/review"), page.getByRole("button", { name: "Approve", exact: true }).click()]);
  expect(request.postDataJSON()).toMatchObject({ action: "approve", edits: [], draft_version: 2 });
  await expect(page.locator(".run-head .status")).toHaveText("Completed");
});

test("a decision that came too late is refused in plain sight", async ({ page }) => {
  const run = await waitingRun(page);
  await page.route("**/events", () => {}); // this tab hears nothing of what happens elsewhere
  await page.goto(`/runs/${run.id}`);
  await expect(page.getByRole("button", { name: "Approve", exact: true })).toBeVisible();
  await run.review({ action: "reject", comment: "The numbers are wrong", edits: [], draft_version: 1 });
  await page.getByRole("button", { name: "Approve", exact: true }).click();
  await expect(page.getByRole("alert")).toContainText("Your decision was not saved.");
  await expect(page.locator(".run-head .status")).toHaveText("Cancelled");
  await expect(page.getByText("The numbers are wrong")).toBeVisible();
});

test("marked words lie on the cited place, also on pages that are stored on their side", async ({ page }) => {
  // The backend stores SAMPLEA with pages turned by 90 and 270 degrees, and SAMPLEC turned by 180.
  await page.goto("/runs/sample-answered?tab=sources");
  const sources = page.locator(".sources .cite");
  await expect(sources.first()).toBeVisible();
  const seen = new Set<string>();
  for (let i = 0; i < (await sources.count()); i++) {
    await sources.nth(i).click();
    await expect(page.locator(".cited-region").first()).toBeInViewport();
    const paper = (await page.getByRole("link", { name: "Open the paper on its own" }).getAttribute("href"))!.split(/[/?]/)[2]!;
    const place = () =>
      page.evaluate(() => {
        const range = [...(CSS.highlights.get("quote") ?? [])][0] as Range | undefined;
        const box = document.querySelector(".cited-region")?.getBoundingClientRect();
        if (!box) return null; // the next paper is still loading
        const words = [...(range?.getClientRects() ?? [])].filter((r) => r.width > 1 && r.height > 1);
        const inside = words.filter((r) => r.x + r.width / 2 >= box.x - 4 && r.x + r.width / 2 <= box.right + 4 && r.y + r.height / 2 >= box.y - 4 && r.y + r.height / 2 <= box.bottom + 4);
        return words.length ? inside.length / words.length : null;
      });
    const isText = !/Figure|Table/.test(await page.locator(".evidence header p").innerText());
    if (!isText) continue;
    await expect.poll(place, { message: `source ${i + 1}, ${paper}` }).toBe(1);
    seen.add(`${paper} ${await page.locator(".pdf-page").innerText()}`);
  }
  expect([...seen].filter((s) => /SAMPLEA Page 1|SAMPLEA Page 2|SAMPLEC/.test(s))).toHaveLength(3);
});

test("a finished run without a full answer is not listed as completed", async ({ page }) => {
  await page.goto("/runs");
  await expect(page.locator(".runs li", { hasText: "paediatric" }).locator(".status")).toHaveText("No answer: not enough evidence");
  await page.goto("/runs/sample-abstained");
  await expect(page.locator(".run-head .status")).toHaveText("No answer: not enough evidence");
});

test("results over different numbers of questions carry a warning", async ({ page }) => {
  await page.route("**/api/experiments", async (route) => {
    const response = await route.fetch();
    const body = await response.json();
    body.experiments.forEach((e: { metrics: { n: number }[] }, i: number) => e.metrics.forEach((m) => (m.n = i ? 2 : 60)));
    await route.fulfill({ response, json: body });
  });
  await page.goto("/experiments");
  const metric = page.locator(".metric").filter({ has: page.getByRole("heading", { name: "Correctness, rated by a person" }) });
  await expect(metric.getByText("different numbers of questions, from 2 to 60")).toBeVisible();
  await expect(metric.locator("svg").first()).toContainText("n=60");
  await expect(metric.locator("svg").first()).toContainText("n=2");
  // Differences exist for all questions only. The table of one group must not list them.
  await metric.getByRole("button", { name: "Show as table" }).click();
  await expect(metric.locator("table")).toHaveCount(2);
  await metric.getByLabel("Questions").selectOption("figure");
  await expect(metric.locator("table")).toHaveCount(1);
});

test("a graph that was cut says so", async ({ page }) => {
  await page.route("**/api/graph/**", async (route) => {
    const response = await route.fetch();
    const body = await response.json();
    const edge = body.edges[0];
    body.edges = Array.from({ length: 150 }, (_, i) => ({ ...edge, edge_id: `${edge.edge_id}-${i}` }));
    await route.fulfill({ response, json: body });
  });
  await page.goto("/graph?entity=model:samplenet-a");
  await expect(page.getByText("Only 150 relationships are loaded")).toBeVisible();
});
