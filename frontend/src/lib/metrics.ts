import { humanise } from "./format";

export interface MetricInfo {
  name: string;
  better?: "higher" | "lower";
  /** A share between 0 and 1. */
  share: boolean;
  unit?: string;
  meaning?: string;
}

/** The measures that mari/evaluation/metrics.py sends to this page, in the order in which they are read. A test compares the two lists. */
const KNOWN: Record<string, MetricInfo> = {
  correctness: { name: "Correctness, rated by a person", meaning: "1 correct, 0.5 partly correct, 0 wrong. This is the main measure.", better: "higher", share: true },
  judge_correctness: { name: "Correctness, rated by a language model", meaning: "Not checked by a person yet, so read it as provisional.", better: "higher", share: true },
  completeness: { name: "Completeness, rated by a person", meaning: "Share of the expected points found in the answer.", better: "higher", share: true },
  gold_shown: { name: "Right evidence shown to the writer", meaning: "Share of the right evidence, as text, figure or table, that the answer was written from.", better: "higher", share: true },
  recall_10: { name: "Recall@10", meaning: "Share of the right evidence among the first 10 results.", better: "higher", share: true },
  ndcg_10: { name: "nDCG@10", meaning: "Rewards the right evidence near the top of the results.", better: "higher", share: true },
  unsupported_rate: { name: "Unsupported claims", meaning: "Share of claims that their own citations do not fully support, judged by a language model.", better: "lower", share: true },
  citation_precision: { name: "Citation precision", meaning: "Share of citations that support their claim, judged by a language model.", better: "higher", share: true },
  location_accuracy: { name: "Location accuracy", meaning: "Share of citations whose text really is on the cited page.", better: "higher", share: true },
  correct_refusal: { name: "Correct refusals", meaning: "Unanswerable questions that were declined.", better: "higher", share: true },
  wrong_refusal: { name: "Wrong refusals", meaning: "Answerable questions that were declined.", better: "lower", share: true },
  latency_s: { name: "Time for one question", better: "lower", share: false, unit: "s" },
  tokens: { name: "Tokens for one question", meaning: "Input and output together.", better: "lower", share: false },
  standard_cost_usd: { name: "Cost of one question", meaning: "At the normal price, without cache discounts.", better: "lower", share: false, unit: "$" },
};
export const KNOWN_METRICS = Object.keys(KNOWN);

/** Known measures first, in reading order; the rest after them. */
export const sortMetrics = (names: string[]): string[] => {
  const rank = (name: string) => (KNOWN_METRICS.indexOf(name) + 1 || KNOWN_METRICS.length + 1);
  return [...names].sort((a, b) => rank(a) - rank(b));
};

const LOWER = /unsupported|contradict|error|latency|cost|token|hallucinat/;

/** Names come from the evaluation code, so an unknown one still has to read well. */
export function metricInfo(metric: string): MetricInfo {
  const known = KNOWN[metric];
  if (known) return known;
  const id = metric.toLowerCase();
  const unit = /latency.*_ms$|_ms$/.test(id) ? "ms" : /_s$|seconds/.test(id) ? "s" : /cost|usd/.test(id) ? "$" : undefined;
  const at = id.match(/^(recall|ndcg|precision|hit_rate|mrr)(?:_?at_?|@|_)(\d+)$/);
  const words: Record<string, string> = { ndcg: "nDCG", mrr: "MRR", recall: "Recall", precision: "Precision", hit_rate: "Hit rate" };
  const name = at ? `${words[at[1]!]}@${at[2]}` : (words[id] ?? humanise(id.replace(/_(ms|s|usd)$/, "")));
  const share = !unit && !/token|count|calls/.test(id);
  // No direction is claimed for a measure that is not recognised.
  const higher = /recall|ndcg|mrr|precision|correct|complete|faithful|accuracy|coverage|success|rate|recovery|validity/.test(id);
  return { name, share, unit, better: LOWER.test(id) ? "lower" : higher ? "higher" : undefined };
}

export function showValue(value: number, metric: string, signed = false): string {
  const { unit, share } = metricInfo(metric);
  const size = Math.abs(value);
  const digits = share ? 2 : unit === "$" ? (size && size < 0.1 ? 4 : 2) : size < 10 ? 1 : 0;
  const text = size.toLocaleString("en-GB", { minimumFractionDigits: share || unit === "$" ? digits : 0, maximumFractionDigits: digits });
  const zero = Number(text.replaceAll(",", "")) === 0;
  const sign = zero ? "" : value < 0 ? "−" : signed ? "+" : "";
  return unit === "$" ? `${sign}$${text}` : `${sign}${text}${unit ? ` ${unit}` : ""}`;
}

/** Round axis marks that cover the whole range. */
export function niceTicks(from: number, end: number): number[] {
  const span = end - from || 1;
  const to = from + span;
  const rough = span / 5;
  const power = 10 ** Math.floor(Math.log10(rough));
  const step = [1, 2, 5, 10].map((m) => m * power).find((s) => s >= rough * 0.999)!;
  const first = Math.floor(from / step + 1e-9);
  const last = Math.ceil(to / step - 1e-9);
  return Array.from({ length: Math.max(1, last - first) + 1 }, (_, i) => Number(((first + i) * step).toPrecision(12)));
}
