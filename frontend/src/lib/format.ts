import type { AgentRole, AnswerStatus, CellState, Claim, PageRegion, RunStatus, RunTotals, VerdictLabel } from "../api/types";

export const ROLE_NAMES: Record<AgentRole, string> = {
  planner: "Planner",
  evidence: "Evidence",
  multimodal: "Multimodal",
  synthesis: "Synthesis",
  verification: "Verification",
  single_agent: "Single agent",
  system: "System",
};

export const STATUS_NAMES: Record<RunStatus, string> = {
  queued: "Waiting to start",
  running: "Running",
  awaiting_review: "Needs your review",
  completed: "Completed",
  failed: "Failed",
  cancelled: "Cancelled",
};

/** What a finished run without a full answer says instead of "Completed". */
export const ANSWER_NAMES: Record<Exclude<AnswerStatus, "answered">, string> = {
  partial: "Partial answer",
  abstained: "No answer: not enough evidence",
};

/** Shown with every statement and table cell that rests on such a value, and in every export. */
export const UNCONFIRMED = "read from the image, not confirmed";

/** What the reader is told about a statement. Two of these are not verdicts, and neither may look like "supported". */
export type Judgement = VerdictLabel | "unchecked" | "unconfirmed";

export const VERDICT_NAMES: Record<Judgement, string> = {
  supported: "Supported",
  partial: "Partly supported",
  unsupported: "Not supported",
  contradicted: "Contradicted",
  unchecked: "Not checked",
  unconfirmed: "Read from the image, not confirmed",
};

export const EMPTY_CELLS: Record<Exclude<CellState, "value">, string> = {
  not_reported: "not found in the papers",
  not_supported: "removed: not supported",
  removed_in_review: "removed in review",
};

export const KIND_NAMES: Record<Claim["kind"], string> = {
  fact: "Fact",
  number: "Number",
  comparison: "Comparison",
  limitation: "Limitation",
  visual: "Figure or table",
  gap: "Candidate research gap",
};

export const CHECK_NAMES: Record<string, string> = {
  citation_exists: "The cited source exists",
  quote_in_source: "The quotation is in the paper",
  numbers_in_evidence: "Numbers match the source",
  entailment: "The source supports the statement",
};

/** 'gather_evidence' to 'Gather evidence'. */
export function humanise(name: string): string {
  const text = name.replaceAll("_", " ").replaceAll("-", " ");
  return text.charAt(0).toUpperCase() + text.slice(1);
}

export function duration(ms: number): string {
  if (ms < 1000) return `${Math.round(ms)} ms`;
  const s = ms / 1000;
  if (s < 60) return `${s < 10 ? s.toFixed(1) : Math.round(s)} s`;
  const whole = Math.round(s);
  return `${Math.floor(whole / 60)} min ${whole % 60} s`;
}

export const count = (n: number): string => n.toLocaleString("en-GB");
export const plural = (n: number, one: string, many = `${one}s`): string => `${count(n)} ${n === 1 ? one : many}`;
export const cost = (usd: number | null | undefined): string => (usd == null ? "not recorded" : usd > 0 && usd < 0.01 ? `$${usd.toFixed(4)}` : `$${usd.toFixed(2)}`);

/**
 * A server that has no figure sends 0. Every answer takes time and tokens, so 0 means "not recorded", and a cost of 0
 * is only believed when tokens were counted.
 */
export function usage(totals: RunTotals): { time: string; tokens: string; cost: string } {
  const tokens = (totals.input_tokens ?? 0) + (totals.output_tokens ?? 0);
  return {
    time: totals.latency_ms ? duration(totals.latency_ms) : "not recorded",
    tokens: tokens ? count(tokens) : "not recorded",
    cost: totals.cost_usd || tokens ? cost(totals.cost_usd) : "not recorded",
  };
}
export const percent = (share: number): string => `${Math.round(share * 100)}%`;

const dateTime = new Intl.DateTimeFormat("en-GB", { day: "numeric", month: "short", year: "numeric", hour: "2-digit", minute: "2-digit" });
export const when = (iso: string): string => dateTime.format(new Date(iso));

export function authors(names: string[]): string {
  if (names.length === 0) return "Authors not listed";
  if (names.length <= 2) return names.join(" and ");
  return `${names[0]} et al.`;
}

/** The position in the file leads, because that is what the viewer shows. The printed number follows if it differs. */
export function pageName(region: Pick<PageRegion, "page" | "page_label">): string {
  const printed = region.page_label;
  return printed && printed !== String(region.page) ? `page ${region.page} (printed ${printed})` : `page ${region.page}`;
}
