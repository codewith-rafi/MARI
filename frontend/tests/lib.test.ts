import { readFileSync } from "node:fs";
import { describe, expect, test } from "vitest";
import type { ClaimVerdict, ComparisonCell, ResearchReport, RunDetail, RunEvent } from "../src/api/types";
import { followRun, readEvents } from "../src/api/sse";
import { request, setTransport } from "../src/api/client";
import { findQuote, findQuoteOrCaption, letters } from "../src/lib/find-quote";
import { pageName, usage } from "../src/lib/format";
import { GRAPH_LIMIT, neighbours } from "../src/lib/graph";
import { KNOWN_METRICS, metricInfo, niceTicks, showValue, sortMetrics } from "../src/lib/metrics";
import { caveats, cellText, indexReport, judgement, judgementCounts, tableToCsv, toMarkdown } from "../src/lib/report";
import { applyEvent, completeActivity, NO_ACTIVITY, updateRun } from "../src/lib/run-state";
import raw from "../sample/data.json";

const data = raw as unknown as { runs: RunDetail[]; script: RunEvent[]; graph: Parameters<typeof neighbours>[0] };
const answered = data.runs.find((r) => r.run_id === "sample-answered")!;
const report = answered.report!;
const withReport = (change: Partial<ResearchReport>, run: Partial<RunDetail> = {}): RunDetail => ({ ...answered, ...run, report: { ...report, ...change } });
const streamOf = (...chunks: (string | Uint8Array)[]) =>
  new ReadableStream<Uint8Array>({ start(c) { for (const chunk of chunks) c.enqueue(typeof chunk === "string" ? new TextEncoder().encode(chunk) : chunk); c.close(); } });
const collect = async (stream: ReadableStream<Uint8Array>) => { const out: string[] = []; for await (const e of readEvents(stream)) out.push(e); return out; };

describe("event stream", () => {
  test("survives chunks cut anywhere, even inside a letter", async () => {
    const bytes = new TextEncoder().encode('id: 1\r\nevent: x\r\ndata: {"a":"é"}\r\n\r\n: ping\r\n\r\ndata: 2\n\n');
    for (let cut = 1; cut < bytes.length; cut++) expect(await collect(streamOf(bytes.slice(0, cut), bytes.slice(cut)))).toEqual(['{"a":"é"}', "2"]);
  });
  test("drops an event that was cut off", async () => {
    expect(await collect(streamOf("data: 1\n\ndata: 2"))).toEqual(["1"]);
  });
  test("resumes after the last event and ignores repeats", async () => {
    const asked: string[] = [];
    const send = (...seq: number[]) => new Response(streamOf(...seq.map((s) => `data: ${JSON.stringify({ type: "status", status: "running", seq: s, run_id: "r", at: "2026-01-01T00:00:00Z" })}\n\n`)));
    setTransport(async (_path, init) => {
      asked.push(new Headers(init?.headers).get("Last-Event-ID")!);
      return asked.length === 1 ? send(1, 2) : send(2, 3);
    });
    const seen: number[] = [];
    let ends = 0;
    await followRun("r", { signal: new AbortController().signal, onEvent: (e) => seen.push(e.seq), onConnection: () => {}, isFinished: async () => ++ends > 1 });
    expect(asked).toEqual(["0", "2"]);
    expect(seen).toEqual([1, 2, 3]);
  });
});

test("a stopped stream delivers nothing more", async () => {
  const event = (seq: number) => `data: ${JSON.stringify({ type: "status", status: "running", seq, run_id: "r", at: "2026-01-01T00:00:00Z" })}\n\n`;
  setTransport(async () => new Response(streamOf(event(1) + event(2) + event(3))));
  const control = new AbortController();
  const seen: number[] = [];
  await followRun("r", { signal: control.signal, onEvent: (e) => (seen.push(e.seq), control.abort()), onConnection: () => {}, isFinished: async () => true });
  expect(seen).toEqual([1]);
});

test("errors keep the server's own explanation", async () => {
  setTransport(async () => new Response('{"code":"unknown_paper","message":"There is no paper."}', { status: 404 }));
  await expect(request("/x")).rejects.toMatchObject({ status: 404, code: "unknown_paper", message: "There is no paper." });
  setTransport(async () => new Response('{"detail":[{"loc":["body","question"],"msg":"too short"}]}', { status: 422 }));
  await expect(request("/x")).rejects.toMatchObject({ message: "The server refused the request. question: too short" });
  setTransport(async () => new Response("", { status: 502 }));
  await expect(request("/x")).rejects.toMatchObject({ code: "unreachable" });
  setTransport(async () => { throw new TypeError("network"); });
  await expect(request("/x")).rejects.toMatchObject({ status: 0 });
});

describe("run activity", () => {
  test("replaying the sample run closes every step", () => {
    const activity = data.script.reduce(applyEvent, NO_ACTIVITY);
    expect(activity.steps).toHaveLength(8);
    expect(activity.steps.every((s) => s.state === "finished" && s.endedAt)).toBe(true);
    expect(activity.toolCalls).toHaveLength(answered.tool_calls.length);
    expect(data.script.reduce(applyEvent, activity).toolCalls).toHaveLength(answered.tool_calls.length);
  });
  test("a node that starts again is a new step, and parallel branches stay apart", () => {
    const step = (seq: number, state: string, sq: string | null) => ({ type: "step", seq, run_id: "r", at: `2026-01-01T00:00:0${seq}Z`, role: "evidence", node: "n", state, sub_question_id: sq, message: "" }) as RunEvent;
    const { steps } = [step(1, "started", "sq-01"), step(2, "started", "sq-02"), step(3, "finished", "sq-01"), step(4, "started", "sq-01")].reduce(applyEvent, NO_ACTIVITY);
    expect(steps.map((s) => [s.subQuestionId, s.state])).toEqual([["sq-01", "finished"], ["sq-02", "running"], ["sq-01", "running"]]);
  });
  test("cancelling stops the steps that were running", () => {
    const activity = data.script.slice(0, 2).reduce(applyEvent, NO_ACTIVITY);
    const cancelled = updateRun(answered, { type: "status", status: "cancelled", seq: 1, run_id: "r", at: "" });
    expect(completeActivity(activity, cancelled).steps[0]!.state).toBe("stopped");
  });
});

describe("report", () => {
  test("numbers sources in reading order and loses no claim", () => {
    const index = indexReport(report);
    expect([...index.numbers.values()]).toEqual(index.cited.map((_, i) => i + 1));
    expect(index.numbers.get(report.claims[0]!.evidence_ids[0]!)).toBe(1);
    const orphaned: ResearchReport = { ...report, sections: [], tables: [], visuals: [] };
    expect(indexReport(orphaned).unplaced).toHaveLength(report.claims.length);
  });
  test("Markdown keeps citations, doubts and the hypothesis label", () => {
    const text = toMarkdown(answered, new Map());
    expect(text).toContain("on the Placeholder-CXR test split. [6][7]");
    expect(text).toContain("contradicted: The chart was read as 0.62");
    expect(text).toContain("candidate hypothesis");
    for (const claim of report.claims) expect(text).toContain(claim.text);
  });
  test("CSV cannot run formulas in Excel, and negative numbers stay numbers", () => {
    const cells = (...texts: string[]) => withReport({ left_out: 0, notes: [], tables: [{ title: "t", columns: texts.map((_, i) => `c${i}`), rows: [{ subject: "=1+1", paper_id: null, cells: texts.map((text) => ({ text, claim_id: null, state: "value" })) }] }] });
    const row = tableToCsv(cells("-0.5", "-cmd", 'say "hi"'), 0).split("\r\n")[1];
    expect(row).toBe(`"'=1+1","","-0.5","","","'-cmd","","","say ""hi""","",""`);
  });
});

describe("nothing looks better than it was checked", () => {
  const verdict = (label: ClaimVerdict["label"], ...checks: [ClaimVerdict["checks"][number]["check"], boolean | null][]): ClaimVerdict => ({ claim_id: "cl-001", label, rationale: "why", checks: checks.map(([check, passed]) => ({ check, passed })) });
  const rejected = [{ node: "review", code: "rejected", message: "Wrong\nnumbers", recovered: true, at: answered.created_at }];

  test("a check that could not be made is not a pass and not partly supported", () => {
    const claim = report.claims[0]!;
    expect(judgement(undefined, claim)).toBe("unchecked");
    expect(judgement(verdict("partial", ["entailment", null]), claim)).toBe("unchecked");
    expect(judgement(verdict("partial", ["quote_in_source", null], ["entailment", true]), claim)).toBe("unchecked");
    expect(judgement(verdict("partial", ["quote_in_source", null], ["entailment", false]), claim)).toBe("partial");
    expect(judgement(verdict("unsupported", ["numbers_in_evidence", false], ["entailment", null]), claim)).toBe("unsupported");
    expect(judgement(verdict("supported", ["entailment", true]), claim)).toBe("supported");
    expect(judgement(verdict("supported", ["entailment", true]), { ...claim, unconfirmed_reading: true })).toBe("unconfirmed");
    const counts = judgementCounts({ ...report, verdicts: report.verdicts.slice(1) });
    expect(counts.unchecked).toBe(judgementCounts(report).unchecked + 1);
    expect(Object.values(counts).reduce((a, b) => a + b)).toBe(report.claims.length);
  });

  test("Markdown starts with how far the run got", () => {
    const top = (run: RunDetail) => toMarkdown(run, new Map()).split("\n")[2]!;
    expect(top(answered)).toMatch(/^Status: Completed\. Configuration E6/);
    expect(top({ ...answered, status: "awaiting_review" })).toContain("**Status: DRAFT, waiting for review. Nobody has approved it.**");
    expect(top({ ...answered, status: "failed" })).toContain("**Status: FAILED RUN.");
    expect(top({ ...answered, status: "cancelled" })).toContain("**Status: CANCELLED RUN.");
    expect(top({ ...answered, status: "cancelled", errors: rejected })).toContain("**Status: REJECTED IN REVIEW. Comment: Wrong numbers**");
  });

  test("both exports carry unconfirmed readings, missing checks, left-out statements and notes", () => {
    const text = toMarkdown(answered, new Map());
    const csv = tableToCsv(answered, 0);
    expect(text).toMatch(/F1 score of 0\.57\. \[\d+\] \*\(read from the image, not confirmed\)\*/);
    expect(text).toMatch(/\| 0\.57 \[\d+\] \(read from the image, not confirmed\) \|/);
    expect(csv).toMatch(/"0\.57","[^"]+","read from the image, not confirmed"/);
    expect(text).toMatch(/1\.5 seconds for each report\. \[\d+\] \*\(not checked: /);
    for (const out of [text, csv]) {
      expect(out).toContain("1 drafted statement was left out of this answer.");
      expect(out).toContain("one part of the question was not searched");
    }
    expect(caveats({ ...report, left_out: 3, notes: [] })).toEqual(["3 drafted statements were left out of this answer."]);
    expect(caveats({ ...report, left_out: 0, notes: [] })).toEqual([]);
  });

  test("CSV names a bad verdict, a table that was never checked, and a rejected run", () => {
    const claimId = report.tables[0]!.rows[0]!.cells[0]!.claim_id!;
    const bad = withReport({ verdicts: report.verdicts.map((v) => (v.claim_id === claimId ? { ...v, label: "contradicted" as const } : v)) });
    expect(tableToCsv(bad, 0)).toMatch(/"Frozen encoder, projection layer, decoder","[^"]+","contradicted"/);
    expect(tableToCsv(withReport({ verdicts: [] }), 0)).toMatch(/"Frozen encoder, projection layer, decoder","[^"]+","not checked"/);
    const clean = { left_out: 0, notes: [] };
    expect(tableToCsv(withReport(clean), 0)).toMatch(/^"Subject"/);
    expect(tableToCsv(withReport(clean, { status: "cancelled", errors: rejected }), 0)).toMatch(/^"Status: REJECTED IN REVIEW\. Comment: Wrong numbers"\r\n"Subject"/);
  });

  test("an empty cell says why it is empty", () => {
    const cell = (state: ComparisonCell["state"]) => cellText({ text: "not reported", claim_id: null, state });
    expect(cell("not_reported")).toBe("not found in the papers");
    expect(cell("not_supported")).toBe("removed: not supported");
    expect(cell("removed_in_review")).toBe("removed in review");
    expect(cellText({ text: "0.81", claim_id: "cl-001", state: "value" })).toBe("0.81");
  });

  test("time, tokens and cost that nobody counted are not shown as 0", () => {
    const none = { llm_calls: 3, tool_calls: 1, input_tokens: 0, output_tokens: 0, cost_usd: 0, latency_ms: 0 };
    expect(usage(none)).toEqual({ time: "not recorded", tokens: "not recorded", cost: "not recorded" });
    expect(usage({ ...none, input_tokens: 10, latency_ms: 1500 })).toEqual({ time: "1.5 s", tokens: "10", cost: "$0.00" });
  });
});

test("the graph page knows where the server cuts the list", () => {
  expect(readFileSync("../src/mari/graph/store.py", "utf8")).toMatch(new RegExp(`def read_neighbourhood\\([^)]*limit: int = ${GRAPH_LIMIT}\\)`));
});

test("a quotation is found although the PDF broke it over lines", () => {
  const layer = document.createElement("div");
  layer.innerHTML = "<span>The ﬁrst net-</span><br><span>work reached “0.81”</span><span> on MIMIC‑CXR.</span>";
  expect(String(findQuote(layer, 'network reached "0.81" on MIMIC-CXR'))).toBe("net-work reached “0.81” on MIMIC‑CXR");
  expect(String(findQuote(layer, "first network"))).toBe("ﬁrst net-work");
  expect(findQuote(layer, "second network")).toBeNull();
  expect(letters("ﬁ-X").at).toEqual([0, 0, 2]);
});

test("only the caption of a table is marked, never the rows that happen to be found", () => {
  const layer = document.createElement("div");
  layer.innerHTML = "<span>Table 2 Results on the test set</span><span>ignored header</span><span>Baseline network</span><span>0.71</span><span>Yes</span>";
  const quote = "Table 2 Results on the test set\nBaseline network | 0.71\nYes\nAnother network | 0.99";
  expect(String(findQuoteOrCaption(layer, quote))).toBe("Table 2 Results on the test set");
  expect(findQuoteOrCaption(layer, "Baseline network\nunknown words here")?.toString()).toBe("Baseline network");
  expect(findQuoteOrCaption(layer, "Yes\nunknown words here")).toBeNull();
});

test("page names lead with the position in the file", () => {
  expect(pageName({ page: 1, page_label: "101" })).toBe("page 1 (printed 101)");
  expect(pageName({ page: 4, page_label: "4" })).toBe("page 4");
});

test("rejected relationships are never shown", () => {
  expect(data.graph.edges.some((e) => e.status === "rejected")).toBe(true);
  expect(neighbours(data.graph, "model:samplenet-b").map((n) => n.relation)).not.toContain("compared with");
});

test("the page knows every measure that the evaluation sends, with the same direction", () => {
  const read = (file: string) => readFileSync(`../src/mari/evaluation/${file}.py`, "utf8");
  const sent = [.../OVERVIEW_METRICS = \(([\s\S]*?)\n\)/.exec(read("analysis"))![1]!.matchAll(/"(\w+)"/g)].map((m) => m[1]!);
  expect(KNOWN_METRICS).toEqual(sent);
  for (const [, name, rest] of read("metrics").matchAll(/ Metric\(\s*"(\w+)",([\s\S]*?)\n? *\),?\n/g)) {
    if (sent.includes(name!)) expect(metricInfo(name!).better, name).toBe(rest!.includes("higher_is_better=False") ? "lower" : "higher");
  }
  expect(sortMetrics(["tokens", "new_one", "correctness"])).toEqual(["correctness", "tokens", "new_one"]);
});

test("measures and axes", () => {
  expect(metricInfo("ndcg_at_10")).toMatchObject({ name: "nDCG@10", better: "higher" });
  expect(metricInfo("unsupported_rate").better).toBe("lower");
  expect(metricInfo("something_new").better).toBeUndefined();
  expect(showValue(-0.1, "recall_at_10", true)).toBe("−0.10");
  expect(showValue(-0.001, "recall_at_10", true)).toBe("0.00");
  expect(showValue(1234, "latency_ms")).toBe("1,234 ms");
  expect(niceTicks(0, 1)).toEqual([0, 0.2, 0.4, 0.6, 0.8, 1]);
  expect(niceTicks(-0.18, 0.28)).toEqual([-0.2, -0.1, 0, 0.1, 0.2, 0.3]);
  expect(niceTicks(0, 0)).toHaveLength(6);
});
