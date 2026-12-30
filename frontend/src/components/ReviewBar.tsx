import { useState } from "react";
import type { ClaimEdit, ResearchReport, ReviewRequest } from "../api/types";
import { plural } from "../lib/format";
import { judgement } from "../lib/report";

export type Decision = Pick<ReviewRequest, "action" | "comment">;

interface Props {
  report: ResearchReport | null;
  edits: Map<string, ClaimEdit>;
  onSend: (decision: Decision) => void;
  sending: boolean;
}

/** The person's decision. Nothing is sent until one of the three buttons is pressed. */
export function ReviewBar({ report, edits, onSend, sending }: Props) {
  const [comment, setComment] = useState("");
  const [step, setStep] = useState<"choose" | "comment" | "reject">("choose");
  const send = (action: Decision["action"]) => onSend({ action, comment: comment.trim() || null });
  const unfinished = [...edits.values()].some((e) => e.action === "rewrite" && !e.text?.trim());
  const verdicts = new Map(report?.verdicts.map((v) => [v.claim_id, v]));
  const open = report?.claims.filter((c) => !edits.has(c.claim_id) && (c.unconfirmed_reading || (verdicts.size > 0 && judgement(verdicts.get(c.claim_id), c) !== "supported"))).length ?? 0;
  const removesAll = report !== null && report.claims.length > 0 && report.claims.every((c) => edits.get(c.claim_id)?.action === "remove");
  const blocked = sending || unfinished || removesAll;
  return (
    <section className="review" aria-label="Your review">
      <h2>Your review</h2>
      <p>
        {!report?.claims.length ? "There are no statements to change. " : edits.size ? `${plural(edits.size, "statement")} changed. ` : "No statement changed. "}
        {open ? <strong>{plural(open, "statement")} that the checks did not confirm will stay as written. </strong> : null}
        {removesAll ? "An answer needs at least one statement. Reject it instead. " : null}
      </p>
      {step === "comment" ? (
        <label>
          What should the agents change?
          <textarea rows={2} value={comment} autoFocus onChange={(e) => setComment(e.target.value)} />
        </label>
      ) : null}
      <div className="tools">
        {step === "choose" ? (
          <>
            <button className="primary" disabled={blocked} onClick={() => send("approve")}>{edits.size ? "Approve with changes" : "Approve"}</button>
            <button disabled={sending || unfinished} onClick={() => setStep("comment")}>Send back for revision</button>
            <button disabled={sending} onClick={() => setStep("reject")}>Reject</button>
          </>
        ) : (
          <>
            {step === "comment" ? (
              <button className="primary" disabled={blocked || !comment.trim()} onClick={() => send("revise")}>Send back</button>
            ) : (
              <button className="danger" disabled={sending} onClick={() => send("reject")}>Reject and end the run</button>
            )}
            <button disabled={sending} onClick={() => setStep("choose")}>Not now</button>
          </>
        )}
      </div>
    </section>
  );
}
