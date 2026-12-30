import { ChevronDown, Lightbulb, Pencil, RotateCcw, Trash2 } from "lucide-react";
import { createContext, type ReactNode, useContext, useState } from "react";
import type { Claim, ClaimEdit, ResearchReport, RunDetail } from "../api/types";
import { pageName, plural, VERDICT_NAMES } from "../lib/format";
import { caveats, judgement, judgementCounts, type ReportIndex } from "../lib/report";
import { Checks } from "./Evidence";
import { Crop, Unconfirmed, VerdictIcon } from "./ui";

export interface ReportContext {
  run: RunDetail;
  report: ResearchReport;
  index: ReportIndex;
  open: (evidenceId: string, claimId?: string) => void;
  /** The citation whose source is open. */
  active: { evidenceId: string; claimId: string | null } | null;
  /** Present while a person is reviewing the answer. */
  review?: { edits: Map<string, ClaimEdit>; edit: (claimId: string, edit: ClaimEdit | null) => void };
}

export const ReportView = createContext<ReportContext | null>(null);
function useReport(): ReportContext {
  const context = useContext(ReportView);
  if (!context) throw new Error("ReportView is missing");
  return context;
}

export function Citations({ claim }: { claim: Claim }) {
  const { index, open, active, report } = useReport();
  if (!claim.evidence_ids.length) return <span className="no-source">no source</span>;
  return (
    <span className="cites">
      {claim.evidence_ids.map((id) => {
        const record = index.evidence.get(id);
        const region = record?.locator.regions[0];
        const place = record ? [record.paper_id, record.locator.label, region && pageName(region)].filter(Boolean).join(", ") : id;
        const isActive = active?.evidenceId === id && (active.claimId === null || active.claimId === claim.claim_id);
        return (
          <button key={id} className="cite" aria-pressed={isActive} aria-label={`Source ${index.numbers.get(id)}: ${place}`} title={place} onClick={() => open(id, claim.claim_id)} disabled={!record && report.evidence.length > 0}>
            {index.numbers.get(id)}
          </button>
        );
      })}
    </span>
  );
}

export function ClaimLine({ claimId }: { claimId: string }) {
  const { index, report, review } = useReport();
  const [expanded, setExpanded] = useState(false);
  const claim = index.claims.get(claimId);
  if (!claim) return null;
  const verdict = index.verdicts.get(claimId);
  // Configurations without a verifier have no verdicts at all. A note above the answer says so.
  const label = report.verdicts.length ? judgement(verdict, claim) : null;
  const doubtful = label !== null && label !== "supported" && label !== "unconfirmed";
  const edit = review?.edits.get(claimId);
  return (
    <li className={`claim${claim.kind === "gap" ? " gap" : ""}${edit?.action === "remove" ? " removed" : ""}`}>
      <span className="margin">{label ? <VerdictIcon label={label} /> : null}</span>
      <div>
        {claim.kind === "gap" ? <p className="gap-label"><Lightbulb /> Candidate hypothesis. Check it against the literature before you rely on it.</p> : null}
        {edit?.action === "rewrite" ? (
          <textarea aria-label="New wording" value={edit.text ?? ""} rows={3} autoFocus onChange={(e) => review?.edit(claimId, { ...edit, text: e.target.value })} aria-invalid={!edit.text?.trim()} />
        ) : (
          <span className="claim-text">{claim.text}</span>
        )}{" "}
        <Citations claim={claim} />{" "}
        {claim.unconfirmed_reading ? <><Unconfirmed />{" "}</> : null}
        {verdict ? (
          <button className="text why" aria-expanded={expanded} onClick={() => setExpanded(!expanded)}>
            {doubtful ? VERDICT_NAMES[label] : "Checks"}
            <ChevronDown />
          </button>
        ) : null}
        {doubtful && !expanded ? <p className="doubt">{verdict?.rationale ?? "The system did not check this statement."}</p> : null}
        {expanded && verdict ? <Checks verdict={verdict} /> : null}
        {review ? <ReviewTools claim={claim} fix={verdict?.suggested_fix ?? null} /> : null}
      </div>
    </li>
  );
}

function ReviewTools({ claim, fix }: { claim: Claim; fix: string | null }) {
  const review = useReport().review!;
  const edit = review.edits.get(claim.claim_id);
  if (edit) {
    return (
      <div className="claim-tools">
        <span>{edit.action === "remove" ? "Will be removed." : edit.text?.trim() ? "Will be replaced. Its sources stay the same." : "Write the new wording, or undo."}</span>
        <button className="text" onClick={() => review.edit(claim.claim_id, null)}><RotateCcw />Undo</button>
      </div>
    );
  }
  const rewrite = (text: string) => review.edit(claim.claim_id, { claim_id: claim.claim_id, action: "rewrite", text });
  return (
    <div className="claim-tools">
      {fix ? <button className="text" onClick={() => rewrite(fix)}>Use suggested wording</button> : null}
      <button className="text" onClick={() => rewrite(claim.text)}><Pencil />Reword</button>
      <button className="text" onClick={() => review.edit(claim.claim_id, { claim_id: claim.claim_id, action: "remove" })}><Trash2 />Remove</button>
    </div>
  );
}

function Section({ heading, claimIds, children }: { heading: string; claimIds: string[]; children?: ReactNode }) {
  return (
    <section>
      <h2>{heading}</h2>
      {children}
      <ul className="claims">{claimIds.map((id) => <ClaimLine key={id} claimId={id} />)}</ul>
    </section>
  );
}

export function Answer() {
  const { report, index, open } = useReport();
  return (
    <article className="answer">
      {report.status === "abstained" ? (
        <div className="abstained">
          <h2>The available papers do not provide enough evidence</h2>
          <p>{report.abstention_reason}</p>
        </div>
      ) : null}
      {report.status === "partial" ? <p className="note"><span>This answer is partial. {report.abstention_reason || "The papers cover only some of the question."}</span></p> : null}
      {report.sections.map((s, i) => <Section key={i} heading={s.heading} claimIds={s.claim_ids} />)}
      {index.unplaced.length ? <Section heading="Other statements" claimIds={index.unplaced.map((c) => c.claim_id)} /> : null}
      {report.visuals.map((visual) => {
        const record = report.evidence.find((e) => e.locator.element_id === visual.element_id);
        const name = record?.locator.label ?? visual.element_id;
        return (
          <Section key={visual.element_id} heading={`${name}, ${visual.element_id.split("-")[0]}`} claimIds={visual.claim_ids}>
            {record ? (
              <button className="figure" onClick={() => open(record.evidence_id)} aria-label={`Open ${name} in the paper`}><Crop elementId={visual.element_id} alt={record.quote || name} /></button>
            ) : (
              <Crop elementId={visual.element_id} alt={name} />
            )}
          </Section>
        );
      })}
    </article>
  );
}

/** What the reader should know before trusting the answer. */
export function Trust({ experimentId }: { experimentId: string }) {
  const { report } = useReport();
  if (!report.claims.length) return null;
  const sourced = report.claims.filter((c) => c.evidence_ids.length).length;
  if (!sourced) return <p className="note bad"><span>This answer has no sources. Configuration {experimentId} answers from the model's memory and does not read the papers.</span></p>;
  if (!report.verdicts.length) return <p className="note"><span>The statements have sources, but the system did not check whether the sources support them. Configuration {experimentId} does not verify claims.</span></p>;
  const counts = judgementCounts(report);
  return (
    <p className="trust">
      {(["supported", "partial", "unsupported", "contradicted", "unconfirmed", "unchecked"] as const).map((label) => {
        const n = counts[label];
        return n ? <span key={label}><VerdictIcon label={label} /> {n} {VERDICT_NAMES[label].toLowerCase()}</span> : null;
      })}
      <span className="quiet">of {plural(report.claims.length, "statement")}{counts.unchecked < report.claims.length ? ", checked by the system against the cited passages" : ". The check could not be made"}</span>
    </p>
  );
}

/** Stands above the tabs, so that it is seen with every part of the answer. */
export function Caveats() {
  const lines = caveats(useReport().report);
  return lines.length ? <div className="note caveats" role="note"><div>{lines.map((line, i) => <p key={i}>{line}</p>)}</div></div> : null;
}
