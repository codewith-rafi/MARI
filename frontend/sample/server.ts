/** Answers the interface's requests from sample/data.json, in the browser. Loaded only by `npm run sample`. */
import type { ClaimEdit, CreateRunRequest, PaperDetail, ResearchReport, ReviewRequest, RunDetail, RunEvent, RunStatus } from "../src/api/types";
import raw from "./data.json";

const data = raw as unknown as {
  papers: Record<string, PaperDetail>;
  pages: Record<string, Record<string, unknown>>;
  evidence: Record<string, unknown>;
  runs: RunDetail[];
  script: RunEvent[];
  graph: { entities: { entity_id: string; name: string; aliases?: string[] }[]; edges: { source_id: string; target_id: string }[] };
  experiments: unknown;
  health: unknown;
};

const json = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
const fail = (status: number, code: string, message: string) => json({ code, message }, status);

interface Live {
  run: RunDetail;
  events: RunEvent[];
  listeners: Set<() => void>;
}
const runs = new Map<string, Live>(data.runs.map((run) => [run.run_id, { run: structuredClone(run), events: [], listeners: new Set() }]));
for (const [runId, last] of [["sample-answered", "completed"], ["sample-review", "awaiting_review"]] as const) {
  const events = structuredClone(data.script).map((e) => ({ ...e, run_id: runId }));
  const end = events.at(-1);
  if (end?.type === "status") end.status = last;
  runs.get(runId)!.events = events;
}
const answered = data.runs.find((r) => r.run_id === "sample-answered")!;
const finished = (status: RunStatus) => status === "completed" || status === "failed" || status === "cancelled";

type Body = RunEvent extends infer E ? (E extends RunEvent ? Omit<E, "seq" | "run_id" | "at"> : never) : never;
function push(live: Live, body: Body): void {
  const event = { ...body, seq: live.events.length + 1, run_id: live.run.run_id, at: new Date().toISOString() } as RunEvent;
  live.events.push(event);
  if (event.type === "status") live.run.status = event.status;
  if (event.type === "plan") live.run.plan = event.plan;
  if (event.type === "report") Object.assign(live.run, { report: event.report, answer_status: event.report.status, draft_version: live.run.draft_version + 1 });
  if (event.type === "tool") live.run.tool_calls.push(event.call);
  if (event.type === "status" && finished(event.status)) live.run.finished_at = event.at;
  for (const listener of live.listeners) listener();
}

/** Speed-up for automated tests: /?speed=20 */
const speed = Number(new URLSearchParams(location.search).get("speed")) || 1;

function create(request: CreateRunRequest): RunDetail {
  const baseline = request.experiment_id === "E0";
  const source = baseline ? data.runs.find((r) => r.run_id === "sample-baseline")! : answered;
  const run: RunDetail = {
    ...structuredClone(source), run_id: `sample-${Date.now().toString(36)}`, question: request.question, experiment_id: request.experiment_id ?? "E6",
    status: "queued", created_at: new Date().toISOString(), finished_at: null, plan: null, report: null, answer_status: null, draft_version: 0, tool_calls: [], usage: [], errors: [],
  };
  const live: Live = { run, events: [], listeners: new Set() };
  runs.set(run.run_id, live);
  const script = baseline ? data.script.filter((e) => e.type === "status" || e.type === "report") : data.script;
  const start = Date.parse(script[0]!.at);
  for (const event of script) {
    setTimeout(
      () => {
        if (finished(live.run.status)) return;
        const { seq: _seq, run_id: _run, at: _at, ...body } = structuredClone(event);
        if (body.type === "report") {
          const report = baseline ? structuredClone(source.report!) : body.report;
          // Only the last two configurations check their claims.
          if (request.experiment_id !== "E6" && request.experiment_id !== "S1") Object.assign(report, { verdicts: [], confidence: null });
          body.report = { ...report, question: request.question };
        }
        if (body.type === "status" && body.status === "completed") {
          Object.assign(live.run, { usage: structuredClone(source.usage), errors: structuredClone(source.errors) });
          if (request.require_review) body.status = "awaiting_review";
        }
        push(live, body as Body);
      },
      baseline ? 800 : (Date.parse(event.at) - start) / speed,
    );
  }
  return run;
}

function withEdits(report: ResearchReport, edits: ClaimEdit[]): ResearchReport {
  const next = structuredClone(report);
  const removed = new Set(edits.filter((e) => e.action === "remove").map((e) => e.claim_id));
  for (const edit of edits) {
    const claim = next.claims.find((c) => c.claim_id === edit.claim_id);
    if (claim && edit.action === "rewrite" && edit.text) claim.text = edit.text;
  }
  const keep = (id: string) => !removed.has(id);
  next.claims = next.claims.filter((c) => keep(c.claim_id));
  next.verdicts = next.verdicts.filter((v) => keep(v.claim_id));
  next.sections = next.sections.map((s) => ({ ...s, claim_ids: s.claim_ids.filter(keep) })).filter((s) => s.claim_ids.length);
  next.visuals = next.visuals.map((v) => ({ ...v, claim_ids: v.claim_ids.filter(keep) })).filter((v) => v.claim_ids.length);
  for (const table of next.tables) for (const row of table.rows) for (const cell of row.cells) if (cell.claim_id && removed.has(cell.claim_id)) Object.assign(cell, { text: "", state: "removed_in_review", claim_id: null });
  next.left_out += removed.size;
  next.confidence = next.verdicts.length ? next.verdicts.filter((v) => v.label === "supported").length / next.verdicts.length : null;
  return next;
}

function review(live: Live, body: ReviewRequest): Response {
  if (live.run.status !== "awaiting_review") return fail(409, "not_awaiting_review", `This run is ${live.run.status}.`);
  if (body.draft_version !== live.run.draft_version) return fail(409, "draft_changed", "This answer has a newer draft.");
  if (body.action === "reject") push(live, { type: "status", status: "cancelled" });
  else {
    push(live, { type: "status", status: "running" });
    setTimeout(() => {
      push(live, { type: "report", report: withEdits(live.run.report!, body.edits ?? []) });
      push(live, { type: "status", status: body.action === "revise" ? "awaiting_review" : "completed" });
    }, 900 / speed);
  }
  return json(live.run);
}

function events(live: Live, after: number, signal?: AbortSignal | null): Response {
  let sent = after;
  let close = () => {};
  const stream = new ReadableStream<Uint8Array>({
    start(controller) {
      const flush = () => {
        for (const event of live.events.filter((e) => e.seq > sent)) {
          sent = event.seq;
          controller.enqueue(new TextEncoder().encode(`id: ${event.seq}\nevent: ${event.type}\ndata: ${JSON.stringify(event)}\n\n`));
        }
        if (finished(live.run.status)) {
          close();
          controller.close();
        }
      };
      close = () => live.listeners.delete(flush);
      signal?.addEventListener("abort", close);
      live.listeners.add(flush);
      flush();
    },
    cancel: () => close(),
  });
  return new Response(stream, { headers: { "Content-Type": "text/event-stream" } });
}

const asset = (name: string) => fetch(`/sample/${name}`);

export async function sampleTransport(path: string, init: RequestInit = {}): Promise<Response> {
  const url = new URL(path, location.origin);
  const [, , resource = "", id = "", action = "", extra = ""] = url.pathname.split("/").map(decodeURIComponent);
  const body = typeof init.body === "string" ? JSON.parse(init.body) : undefined;
  await new Promise((resolve) => setTimeout(resolve, 60));
  if (resource === "health") return json(data.health);
  if (resource === "experiments") return json(data.experiments);
  if (resource === "evidence") return data.evidence[id] ? json(data.evidence[id]) : fail(404, "unknown_evidence", `There is no evidence '${id}'.`);
  if (resource === "elements") return asset(`${id}.png`);
  if (resource === "graph") {
    if (!id) {
      const query = (url.searchParams.get("query") ?? "").toLowerCase();
      const found = data.graph.entities.filter((e) => [e.name, ...(e.aliases ?? [])].some((n) => n.toLowerCase().includes(query)));
      return json({ matches: found.map((entity) => ({ entity, score: 1 })) });
    }
    let ids = new Set([id]);
    if (!data.graph.entities.some((e) => e.entity_id === id)) return json({ entities: [], edges: [] });
    for (let hop = 0; hop < Number(url.searchParams.get("hops") ?? 1); hop++) {
      const near = data.graph.edges.filter((e) => ids.has(e.source_id) || ids.has(e.target_id));
      ids = new Set([...ids, ...near.flatMap((e) => [e.source_id, e.target_id])]);
    }
    return json({ entities: data.graph.entities.filter((e) => ids.has(e.entity_id)), edges: data.graph.edges.filter((e) => ids.has(e.source_id) && ids.has(e.target_id)) });
  }
  if (resource === "papers") {
    if (!id) {
      const words = (url.searchParams.get("query") ?? "").toLowerCase().split(/\s+/).filter(Boolean);
      const papers = Object.values(data.papers).filter((p) => words.every((w) => `${p.title} ${p.authors?.join(" ")}`.toLowerCase().includes(w)));
      return json({ papers, total: papers.length });
    }
    if (!data.papers[id]) return fail(404, "unknown_paper", `There is no paper '${id}'.`);
    if (action === "pdf") return asset(`${id}.pdf`);
    if (action === "pages") return data.pages[id]?.[extra] ? json(data.pages[id][extra]) : fail(404, "unknown_page", `'${id}' has no page ${extra}.`);
    return json(data.papers[id]);
  }
  if (resource === "runs") {
    if (!id) {
      if (init.method === "POST") return json(create(body as CreateRunRequest), 202);
      const all = [...runs.values()].map((l) => l.run).sort((a, b) => b.created_at.localeCompare(a.created_at));
      const offset = Number(url.searchParams.get("offset") ?? 0);
      return json({ runs: all.slice(offset, offset + Number(url.searchParams.get("limit") ?? 20)), total: all.length });
    }
    const live = runs.get(id);
    if (!live) return fail(404, "unknown_run", `There is no run '${id}'. Sample runs are forgotten when the page reloads.`);
    if (action === "events") return events(live, Number(new Headers(init.headers).get("Last-Event-ID") ?? 0), init.signal);
    if (action === "review") return review(live, body as ReviewRequest);
    if (action === "cancel") {
      push(live, { type: "status", status: "cancelled" });
      return json(live.run);
    }
    return json(live.run);
  }
  return fail(404, "error", "Not found");
}
