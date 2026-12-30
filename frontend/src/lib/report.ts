/** Questions the interface asks about a report. */
import type { Claim, ClaimVerdict, ComparisonCell, EvidenceRecord, ResearchReport, RunDetail } from "../api/types";
import { EMPTY_CELLS, type Judgement, KIND_NAMES, pageName, UNCONFIRMED, VERDICT_NAMES, when } from "./format";
import { rejection } from "./run-state";

export interface ReportIndex {
  claims: Map<string, Claim>;
  verdicts: Map<string, ClaimVerdict>;
  evidence: Map<string, EvidenceRecord>;
  /** Citation numbers, in the order in which a reader first meets each source. */
  numbers: Map<string, number>;
  cited: EvidenceRecord[];
  /** Claims that no section, table or figure shows. They must not disappear silently. */
  unplaced: Claim[];
}

export function indexReport(report: ResearchReport): ReportIndex {
  const claims = new Map(report.claims.map((c) => [c.claim_id, c]));
  const order = [
    ...report.sections.flatMap((s) => s.claim_ids),
    ...report.tables.flatMap((t) => t.rows.flatMap((r) => r.cells.flatMap((c) => (c.claim_id ? [c.claim_id] : [])))),
    ...report.visuals.flatMap((v) => v.claim_ids),
  ];
  const placed = new Set(order);
  const evidence = new Map(report.evidence.map((e) => [e.evidence_id, e]));
  const numbers = new Map<string, number>();
  for (const claimId of [...order, ...claims.keys()]) {
    for (const evidenceId of claims.get(claimId)?.evidence_ids ?? []) {
      if (!numbers.has(evidenceId)) numbers.set(evidenceId, numbers.size + 1);
    }
  }
  return {
    claims,
    verdicts: new Map(report.verdicts.map((v) => [v.claim_id, v])),
    evidence,
    numbers,
    cited: [...numbers.keys()].flatMap((id) => evidence.get(id) ?? []),
    unplaced: report.claims.filter((c) => !placed.has(c.claim_id)),
  };
}

/**
 * A check that could not be made is neither a pass nor "partly supported". A value that only the vision model read is not
 * "supported" either, because the check compared it with nothing but that reading.
 */
export function judgement(verdict: ClaimVerdict | undefined, claim: Claim | undefined): Judgement {
  if (!verdict) return "unchecked";
  if (verdict.label === "supported" && claim?.unconfirmed_reading) return "unconfirmed";
  if (verdict.label !== "partial") return verdict.label;
  const missing = verdict.checks.filter((c) => c.passed === null);
  const failed = verdict.checks.some((c) => c.passed === false);
  return missing.some((c) => c.check === "entailment") || (missing.length && !failed) ? "unchecked" : "partial";
}

/** One entry for each statement, also for those without a verdict. */
export function judgementCounts(report: ResearchReport): Record<Judgement, number> {
  const verdicts = new Map(report.verdicts.map((v) => [v.claim_id, v]));
  const counts: Record<Judgement, number> = { supported: 0, partial: 0, unsupported: 0, contradicted: 0, unchecked: 0, unconfirmed: 0 };
  for (const claim of report.claims) counts[judgement(verdicts.get(claim.claim_id), claim)] += 1;
  return counts;
}

/** What has to stand next to a statement or a table cell wherever it is shown. Empty when there is nothing to warn of. */
export function warnings(claim: Claim, verdict: ClaimVerdict | undefined, verified: boolean): string[] {
  const label = judgement(verdict, claim);
  return [
    ...(verified && label !== "supported" && label !== "unconfirmed" ? [VERDICT_NAMES[label].toLowerCase()] : []),
    ...(claim.unconfirmed_reading ? [UNCONFIRMED] : []),
    ...(claim.evidence_ids.length ? [] : ["no source"]),
  ];
}

/** The words of a table cell. An empty cell says why it is empty, whatever text the server sent with it. */
export const cellText = (cell: ComparisonCell): string => (cell.state && cell.state !== "value" ? EMPTY_CELLS[cell.state] : cell.text);

/** What the reader has to know besides the statements themselves. */
export function caveats(report: ResearchReport): string[] {
  const n = report.left_out ?? 0;
  return [...(n ? [`${n === 1 ? "1 drafted statement was" : `${n} drafted statements were`} left out of this answer.`] : []), ...(report.notes ?? [])];
}

/** How far a run got. An exported file has to say it, because the page that says it stays behind. */
export function standing(run: RunDetail): { text: string; final: boolean } {
  const rejected = rejection(run.errors);
  switch (run.status) {
    case "completed":
      return { text: "Completed.", final: true };
    case "awaiting_review":
      return { text: "DRAFT, waiting for review. Nobody has approved it.", final: false };
    case "failed":
      return { text: "FAILED RUN. It stopped before it finished, and nobody approved this draft.", final: false };
    case "cancelled":
      return rejected
        ? { text: `REJECTED IN REVIEW.${rejected.message ? ` Comment: ${rejected.message}` : ""}`, final: false }
        : { text: "CANCELLED RUN. Nobody approved this draft.", final: false };
    default:
      return { text: "DRAFT. The agents were still working on it.", final: false };
  }
}

export function sourceName(record: EvidenceRecord): string {
  const region = record.locator.regions[0];
  return [record.paper_id, record.locator.label, region && pageName(region)].filter(Boolean).join(", ");
}

const escapeCell = (text: string) => text.replaceAll("\\", "\\\\").replaceAll("|", "\\|").replace(/\s*\n\s*/g, " ");

const oneLine = (text: string) => text.replace(/\s+/g, " ").trim();

/** The answer as Markdown. It starts with its standing, and every claim keeps its citations and its doubts. */
export function toMarkdown(run: RunDetail, titles: Map<string, string>, notice?: string): string {
  const report = run.report;
  if (!report) return "";
  const verified = report.verdicts.length > 0;
  const index = indexReport(report);
  const cites = (claim: Claim) => claim.evidence_ids.map((id) => `[${index.numbers.get(id)}]`).join("");
  const sentence = (claimId: string) => {
    const claim = index.claims.get(claimId);
    if (!claim) return "";
    const verdict = index.verdicts.get(claimId);
    const doubtful = verdict && !["supported", "unconfirmed"].includes(judgement(verdict, claim));
    const notes = [
      claim.kind === "gap" ? "candidate hypothesis, needs checking against the literature" : null,
      ...warnings(claim, verdict, verified).map((words, i) => (doubtful && i === 0 ? `${words}: ${verdict.rationale}` : words)),
    ].filter(Boolean);
    return `- ${claim.text} ${cites(claim)}${notes.length ? ` *(${oneLine(notes.join("; "))})*` : ""}`.trimEnd();
  };
  const out: string[] = [];
  if (notice) out.push(`> **${notice}**`, "");
  out.push(`# ${report.question}`, "");
  const state = standing(run);
  out.push(`${state.final ? `Status: ${state.text}` : `**Status: ${oneLine(state.text)}**`} Configuration ${run.experiment_id}, asked on ${when(run.created_at)}.`, "");
  if (report.status === "abstained") out.push(`**The available papers do not provide enough evidence.** ${report.abstention_reason ?? ""}`, "");
  if (report.status === "partial") out.push(`**This answer is partial.** ${report.abstention_reason || "The papers cover only some of the question."}`, "");
  for (const caveat of caveats(report)) out.push(`> ${oneLine(caveat)}`, "");
  if (report.claims.length && !verified) out.push("*The claims in this answer were not verified.*", "");
  for (const section of report.sections) out.push(`## ${section.heading}`, "", ...section.claim_ids.map(sentence), "");
  if (index.unplaced.length) out.push("## Other statements", "", ...index.unplaced.map((c) => sentence(c.claim_id)), "");
  for (const table of report.tables) {
    out.push(`## ${table.title}`, "", `| | ${table.columns.map(escapeCell).join(" | ")} |`, `|---|${table.columns.map(() => "---|").join("")}`);
    for (const row of table.rows) {
      const cells = row.cells.map((cell) => {
        const claim = cell.claim_id ? index.claims.get(cell.claim_id) : undefined;
        const verdict = cell.claim_id ? index.verdicts.get(cell.claim_id) : undefined;
        const doubts = claim ? warnings(claim, verdict, verified) : [];
        return escapeCell(cellText(cell)) + (claim ? ` ${cites(claim)}` : "") + (doubts.length ? ` (${doubts.join("; ")})` : "");
      });
      out.push(`| **${escapeCell(row.subject)}** | ${cells.join(" | ")} |`);
    }
    out.push("");
  }
  for (const visual of report.visuals) {
    const label = report.evidence.find((e) => e.locator.element_id === visual.element_id)?.locator.label ?? visual.element_id;
    out.push(`## ${label}, ${visual.element_id.split("-")[0]}`, "", ...visual.claim_ids.map(sentence), "");
  }
  if (index.cited.length) {
    out.push("## Sources", "");
    for (const record of index.cited) {
      const title = titles.get(record.paper_id);
      out.push(`${index.numbers.get(record.evidence_id)}. ${title ? `${title}. ` : ""}${sourceName(record)}. "${record.quote.replace(/\s+/g, " ")}"`);
    }
    out.push("");
  }
  return out.join("\n");
}

/** One table. Each column is followed by its sources and by what the check found, so that a doubtful value cannot look clean. */
export function tableToCsv(run: RunDetail, tableIndex: number, notice?: string): string {
  const report = run.report;
  const table = report?.tables[tableIndex];
  if (!report || !table) return "";
  const verified = report.verdicts.length > 0;
  const index = indexReport(report);
  const quote = (text: string) => {
    // A leading =, +, - or @ would run as a formula in Excel. Plain negative numbers are safe.
    const safe = /^[=+\-@\t]/.test(text) && !/^-?\d+(\.\d+)?$/.test(text) ? `'${text}` : text;
    return `"${safe.replaceAll('"', '""')}"`;
  };
  const rows = [["Subject", "Paper", ...table.columns.flatMap((c) => [c, `${c}: source`, `${c}: check`])]];
  for (const row of table.rows) {
    rows.push([
      row.subject,
      row.paper_id ?? "",
      ...row.cells.flatMap((cell) => {
        const claim = cell.claim_id ? index.claims.get(cell.claim_id) : undefined;
        const sources = claim?.evidence_ids.flatMap((id) => index.evidence.get(id) ?? []).map(sourceName) ?? [];
        const verdict = cell.claim_id ? index.verdicts.get(cell.claim_id) : undefined;
        const doubts = claim ? warnings(claim, verdict, verified) : [];
        const check = claim ? [verified && judgement(verdict, claim) === "supported" ? "supported" : null, verified ? null : "not checked", ...doubts].filter(Boolean) : [];
        return [cellText(cell), sources.join("; "), check.join("; ")];
      }),
    ]);
  }
  const lines = rows.map((r) => r.map(quote).join(","));
  const state = standing(run);
  const above = [notice, state.final ? null : `Status: ${state.text}`, report.status === "partial" ? "This answer is partial." : null, ...caveats(report)];
  lines.unshift(...above.filter((line) => line != null).map((line) => quote(oneLine(line))));
  return lines.join("\r\n") + "\r\n";
}

export const kindName = (claim: Claim): string => KIND_NAMES[claim.kind];
