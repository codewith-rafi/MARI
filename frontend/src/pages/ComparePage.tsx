import { useQuery } from "@tanstack/react-query";
import type { ReactNode } from "react";
import { Link, useSearchParams } from "react-router";
import { api } from "../api/client";
import type { RunDetail } from "../api/types";
import { ErrorNote, Loading, Page, StatusMark, Unconfirmed, VerdictIcon } from "../components/ui";
import { count, usage, VERDICT_NAMES, when } from "../lib/format";
import { caveats, indexReport, judgement, judgementCounts } from "../lib/report";
import { isFinished } from "../lib/run-state";

const ANSWERS = { answered: "Answered", partial: "Answered in part", abstained: "Declined: not enough evidence" };

const ROWS: [label: string, show: (run: RunDetail) => ReactNode][] = [
  ["Configuration", (r) => r.experiment_id],
  ["State", (r) => <StatusMark status={r.status} answer={r.report?.status} />],
  ["Outcome", (r) => (r.report ? ANSWERS[r.report.status] : "No answer")],
  ["Statements", (r) => count(r.report?.claims.length ?? 0)],
  ["Left out", (r) => count(r.report?.left_out ?? 0)],
  ["Without a source", (r) => count(r.report?.claims.filter((c) => !c.evidence_ids.length).length ?? 0)],
  ["Checked", (r) => {
    if (!r.report?.verdicts.length) return "Not checked";
    const counts = judgementCounts(r.report);
    return <span className="trust">{(Object.keys(counts) as (keyof typeof counts)[]).filter((k) => counts[k]).map((k) => <span key={k}><VerdictIcon label={k} /> {counts[k]} {VERDICT_NAMES[k].toLowerCase()}</span>)}</span>;
  }],
  ["Papers cited", (r) => count(new Set(r.report ? indexReport(r.report).cited.map((e) => e.paper_id) : []).size)],
  ["Passages, tables and figures cited", (r) => count(r.report ? indexReport(r.report).cited.length : 0)],
  ["Time", (r) => usage(r.totals).time],
  ["Tokens", (r) => usage(r.totals).tokens],
  ["Cost", (r) => usage(r.totals).cost],
];

/** Two runs next to each other. The usual case is one question under two configurations. */
export function ComparePage() {
  const [params, setParams] = useSearchParams();
  const ids = [params.get("a") ?? "", params.get("b") ?? ""];
  const list = useQuery({ queryKey: ["runs", 100, 0], queryFn: ({ signal }) => api.runs(100, 0, signal) });
  const a = useQuery({ queryKey: ["run", ids[0]], queryFn: ({ signal }) => api.run(ids[0]!, signal), enabled: !!ids[0] });
  const b = useQuery({ queryKey: ["run", ids[1]], queryFn: ({ signal }) => api.run(ids[1]!, signal), enabled: !!ids[1] });
  const runs = [a.data, b.data];
  const options = list.data?.runs.filter((r) => isFinished(r.status)) ?? [];
  const pick = (side: "a" | "b", id: string) => setParams((p) => { const next = new URLSearchParams(p); if (id) next.set(side, id); else next.delete(side); return next; }, { replace: true });
  const both = runs[0] && runs[1];
  return (
    <Page title="Compare runs" wide>
      <h1>Compare runs</h1>
      <div className="compare-pick">
        {(["a", "b"] as const).map((side, i) => (
          <label key={side}>{i ? "Second run" : "First run"}
            <select value={ids[i]} onChange={(e) => pick(side, e.target.value)}>
              <option value="">Choose a finished run</option>
              {ids[i] && !options.some((r) => r.run_id === ids[i]) ? <option value={ids[i]}>{ids[i]}</option> : null}
              {options.map((r) => <option key={r.run_id} value={r.run_id}>{r.experiment_id}: {r.question.length > 70 ? `${r.question.slice(0, 70)}…` : r.question} ({when(r.created_at)})</option>)}
            </select>
          </label>
        ))}
      </div>
      {[list, a, b].map((q, i) => (q.error ? <ErrorNote key={i} error={q.error} /> : null))}
      {(ids[0] && a.isPending) || (ids[1] && b.isPending) ? <Loading label="Loading the runs" /> : null}
      {both && runs[0]!.question.trim() !== runs[1]!.question.trim() ? <p className="note"><span>These runs answer different questions, so their numbers cannot be compared directly.</span></p> : null}
      {both ? (
        <>
          <div className="scroll-x" tabIndex={0} role="region" aria-label="Comparison of two runs">
            <table className="grid pair">
              <thead><tr><td />{runs.map((r, i) => <th key={i} scope="col"><Link to={`/runs/${encodeURIComponent(r!.run_id)}`}>{r!.question}</Link></th>)}</tr></thead>
              <tbody>
                {ROWS.map(([label, show]) => <tr key={label}><th scope="row">{label}</th>{runs.map((r, i) => <td key={i}>{show(r!)}</td>)}</tr>)}
                <tr>
                  <th scope="row">Answer</th>
                  {runs.map((r, i) => (
                    <td key={i} className="pair-answer">
                      {r!.report?.abstention_reason ? <p>{r!.report.abstention_reason}</p> : null}
                      {r!.report ? caveats(r!.report).map((line, n) => <p key={n} className="quiet">{line}</p>) : null}
                      <ul className="claims">
                        {r!.report?.claims.map((c) => {
                          const verdict = r!.report!.verdicts.find((v) => v.claim_id === c.claim_id);
                          return <li key={c.claim_id} className="claim"><span className="margin">{r!.report!.verdicts.length ? <VerdictIcon label={judgement(verdict, c)} /> : null}</span><span>{c.text}{c.unconfirmed_reading ? <> <Unconfirmed /></> : null}{c.kind === "gap" ? <em> (candidate hypothesis)</em> : null}{c.evidence_ids.length ? null : <span className="no-source"> no source</span>}</span></li>;
                        })}
                      </ul>
                    </td>
                  ))}
                </tr>
              </tbody>
            </table>
          </div>
          <p className="quiet">One pair of answers shows how the configurations behave. It does not show which is better: the Experiments page does that over the whole benchmark.</p>
        </>
      ) : null}
    </Page>
  );
}
