import { useQueries, useQuery } from "@tanstack/react-query";
import { ExternalLink, X } from "lucide-react";
import { useMemo } from "react";
import { Link } from "react-router";
import { api } from "../api/client";
import type { Claim, ClaimVerdict, EvidenceRecord, VisualReading } from "../api/types";
import { judgement } from "../lib/report";
import { authors, CHECK_NAMES, pageName } from "../lib/format";
import { PdfViewer } from "./PdfViewer";
import { Unconfirmed, VerdictIcon } from "./ui";

const paperQuery = (paperId: string) => ({
  queryKey: ["paper", paperId],
  queryFn: ({ signal }: { signal: AbortSignal }) => api.paper(paperId, signal),
  staleTime: Infinity,
});
export const usePaper = (paperId: string) => useQuery(paperQuery(paperId));

/** Titles for a set of papers. A paper that cannot be loaded is missing from the map. */
export function useTitles(paperIds: string[]): Map<string, string> {
  return useQueries({
    queries: paperIds.map(paperQuery),
    combine: (results) => new Map(results.flatMap((r) => (r.data ? [[r.data.paper_id, r.data.title] as const] : []))),
  });
}

const READING_NOTES: Record<NonNullable<VisualReading["check"]>, string> = {
  matched: "Also printed in the paper",
  mismatched: "The paper's text gives a different value",
  unchecked: "Read from the image only, not confirmed",
  printed: "This value is printed in the figure. Whether it belongs to this name was not checked",
};

/** Printed words first, then what the vision model added. The two never share a style. */
export function SourceText({ record }: { record: EvidenceRecord }) {
  const reading = record.interpretation;
  return (
    <>
      {record.quote.trim() ? <blockquote className="printed">{record.quote}</blockquote> : <p className="quiet">This {record.kind} has no caption or text.</p>}
      {reading ? (
        <section className="read-by-model">
          <h4>What the vision model saw</h4>
          <p>{reading.description}</p>
          {reading.readings?.length ? (
            <table>
              <thead><tr><th>Reading</th><th>Value</th><th>Check</th></tr></thead>
              <tbody>
                {reading.readings.map((r, i) => (
                  <tr key={i} className={`reading-${r.check ?? "unchecked"}`}>
                    <td>{r.name}</td>
                    <td className="number">{r.value}{r.unit ? ` ${r.unit}` : ""}</td>
                    <td>{READING_NOTES[r.check ?? "unchecked"]}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : null}
          <p className="quiet">Written by {reading.model}, not by the authors of the paper.</p>
        </section>
      ) : null}
    </>
  );
}

interface PaneProps {
  record: EvidenceRecord;
  number?: number;
  claim?: Claim;
  verdict?: ClaimVerdict;
  onClose: () => void;
}

/** The source of one claim: the claim, the quotation and the original page, side by side with the answer. */
export function EvidencePane({ record, number, claim, verdict, onClose }: PaneProps) {
  const paper = usePaper(record.paper_id);
  const { regions, label } = record.locator;
  const target = useMemo(() => ({ key: `${record.evidence_id}/${claim?.claim_id ?? ""}`, regions: record.locator.regions, quote: record.quote }), [record, claim?.claim_id]);
  return (
    <aside className="evidence" aria-label="Source">
      <header>
        <div>
          <h2>{number ? <span className="cite as-label">{number}</span> : null} {paper.data?.title ?? record.paper_id}</h2>
          <p className="quiet">
            {paper.data ? `${authors(paper.data.authors ?? [])}, ${paper.data.year ?? "year not listed"}. ` : ""}
            <strong>{[label, regions[0] && pageName(regions[0])].filter(Boolean).join(", ")}</strong>
          </p>
        </div>
        <Link className="button icon" to={`/papers/${record.paper_id}?ev=${record.evidence_id}`} aria-label="Open the paper on its own" title="Open the paper on its own"><ExternalLink /></Link>
        <button className="icon" onClick={onClose} aria-label="Close the source"><X /></button>
      </header>
      <div className="evidence-text">
        {claim ? (
          <p className="claim-asked">
            {verdict ? <VerdictIcon label={judgement(verdict, claim)} /> : null}
            <span>{claim.text}{claim.unconfirmed_reading ? <> <Unconfirmed /></> : null}</span>
          </p>
        ) : null}
        <SourceText record={record} />
      </div>
      <PdfViewer paperId={record.paper_id} target={target} />
    </aside>
  );
}

export function Checks({ verdict }: { verdict: ClaimVerdict }) {
  return (
    <div className="checks">
      <p>{verdict.rationale}</p>
      {verdict.suggested_fix ? <p><strong>Suggested wording:</strong> {verdict.suggested_fix}</p> : null}
      <ul>
        {verdict.checks.map((c) => (
          <li key={c.check} className={c.passed ? "passed" : c.passed === null ? "not-made" : "not-passed"}>
            {CHECK_NAMES[c.check] ?? c.check}: <strong>{c.passed ? "yes" : c.passed === null ? "not checked" : "no"}</strong>
            {c.detail ? `. ${c.detail}` : ""}
          </li>
        ))}
      </ul>
    </div>
  );
}
