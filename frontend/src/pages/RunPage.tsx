import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useMemo, useState } from "react";
import { Link, useParams, useSearchParams } from "react-router";
import { api, RequestError } from "../api/client";
import type { ClaimEdit } from "../api/types";
import { Activity } from "../components/Activity";
import { Comparison } from "../components/Comparison";
import { EvidencePane, useTitles } from "../components/Evidence";
import { Answer, Caveats, type ReportContext, ReportView, Trust } from "../components/Report";
import { type Decision, ReviewBar } from "../components/ReviewBar";
import { ErrorNote, Loading, save, SaveButton, StatusMark, useTitle } from "../components/ui";
import { pageName, plural, usage, when } from "../lib/format";
import { exportNotice, fileName } from "../lib/mode";
import { indexReport, toMarkdown } from "../lib/report";
import { isFinished, rejection } from "../lib/run-state";
import { useRun } from "../lib/use-run";

const NO_EDITS = new Map<string, ClaimEdit>();

type Tab = "answer" | "comparison" | "sources" | "activity";

export function RunPage() {
  const { runId = "" } = useParams();
  // A new key gives every run its own state, so edits never move from one run to another.
  return <Run key={runId} runId={runId} />;
}

function Run({ runId }: { runId: string }) {
  const { run, activity, error, refetch, reconnecting } = useRun(runId);
  const client = useQueryClient();
  const [params, setParams] = useSearchParams();
  // Claim ids start again with every draft, so an edit counts only for the draft on which it was made.
  const [drafts, setDrafts] = useState(new Map<number, Map<string, ClaimEdit>>());
  const version = run?.draft_version ?? 0;
  const edits = drafts.get(version) ?? NO_EDITS;
  const report = run?.report ?? null;
  const index = useMemo(() => (report ? indexReport(report) : null), [report]);
  const titles = useTitles(useMemo(() => [...new Set(index?.cited.map((e) => e.paper_id))], [index]));
  const cancel = useMutation({ mutationFn: () => api.cancel(runId), onSuccess: (next) => client.setQueryData(["run", runId], next), onError: () => void refetch() });
  const send = useMutation({
    mutationFn: (decision: Decision) => api.review(runId, { ...decision, draft_version: version, edits: decision.action === "reject" ? [] : [...edits.values()] }),
    onSuccess: (next) => {
      client.setQueryData(["run", runId], next);
      setDrafts(new Map());
    },
    // Someone may have answered in another tab. Show where the run really is.
    onError: () => client.invalidateQueries({ queryKey: ["run", runId] }),
  });
  useTitle(run?.question ?? "Answer");

  if (!run) return <main className="page">{error ? <ErrorNote error={error} retry={() => void refetch()} /> : <Loading label="Loading the answer" />}</main>;

  const rejected = rejection(run.errors);
  const reviewing = run.status === "awaiting_review";
  // Work must not vanish without a word when the run moves on, for example because of a review in another tab.
  const unsent = send.isPending ? [] : [...drafts].flatMap(([v, changes]) => (reviewing && v === version ? [] : [...changes.values()]));
  const wordings = unsent.filter((e) => e.action === "rewrite" && e.text?.trim());
  const used = usage(run.totals);
  const change = (values: Record<string, string | null>, replace = false) =>
    setParams((current) => {
      const next = new URLSearchParams(current);
      for (const [key, value] of Object.entries(values)) if (value) next.set(key, value); else next.delete(key);
      return next;
    }, { replace, preventScrollReset: true });

  const tabs: { id: Tab; label: string }[] = [
    ...(report ? [{ id: "answer" as const, label: "Answer" }] : []),
    ...(report?.tables.length ? [{ id: "comparison" as const, label: "Comparison" }] : []),
    ...(index?.cited.length ? [{ id: "sources" as const, label: `Sources (${index.cited.length})` }] : []),
    { id: "activity", label: "How it was made" },
  ];
  const tab = tabs.find((t) => t.id === params.get("tab"))?.id ?? tabs[0]!.id;
  const evidenceId = params.get("ev");
  const claimId = params.get("claim");
  const record = evidenceId ? index?.evidence.get(evidenceId) : undefined;

  const context: ReportContext | null = report && index && {
    run,
    report,
    index,
    open: (ev, claim) => change({ ev, claim: claim ?? null }),
    active: record ? { evidenceId: record.evidence_id, claimId } : null,
    review: reviewing
      ? {
          edits,
          edit: (id, edit) => setDrafts((current) => {
            const next = new Map(current.get(version));
            if (edit) next.set(id, edit); else next.delete(id);
            return new Map(current).set(version, next);
          }),
        }
      : undefined,
  };

  return (
    <div className={record ? "split" : undefined}>
      <main className="page run">
        <header className="run-head">
          <h1>{run.question}</h1>
          <p className="facts">
            <StatusMark status={run.status} answer={report?.status} />
            <span>{when(run.created_at)}</span>
            <Link to="/experiments">Configuration {run.experiment_id}</Link>
            {isFinished(run.status) ? <span>{used.time === "not recorded" ? "time " : ""}{used.time}, {used.cost === "not recorded" ? "cost " : ""}{used.cost}</span> : null}
          </p>
          {context ? <ReportView value={context}><Trust experimentId={run.experiment_id} /><Caveats /></ReportView> : null}
          {send.error ? (
            <ErrorNote error={send.error}>
              <p>{send.error instanceof RequestError && send.error.status === 409 ? "Your decision was not saved. The page now shows where the answer stands." : "Your decision was not saved."}</p>
            </ErrorNote>
          ) : null}
          {unsent.length ? (
            <div className="note" role="alert">
              <div>
                <p>This answer moved on while you were changing it. {plural(unsent.length, "change")} of yours belonged to the earlier version and {unsent.length === 1 ? "was" : "were"} not used.</p>
                {wordings.length ? <><p>Your wording, in case you still need it:</p><ul>{wordings.map((e, i) => <li key={i}>{e.text}</li>)}</ul></> : null}
                <button onClick={() => setDrafts(new Map(reviewing && edits.size ? [[version, edits]] : []))}>Dismiss</button>
              </div>
            </div>
          ) : null}
          {reconnecting ? <p className="note" role="status"><span>The live connection dropped. Reconnecting; the run itself is not affected.</span></p> : null}
          {run.status === "failed" ? <div className="note bad" role="alert"><span>This run stopped before it finished. {run.errors.findLast((e) => !e.recovered)?.message ?? "The server did not say why."}</span></div> : null}
          {run.status === "cancelled" && report ? <p className="note bad"><span>{rejected ? `This answer was rejected in review.${rejected.message ? ` Comment: ${rejected.message}` : ""}` : "This run was cancelled."} The text below is a draft that nobody approved.</span></p> : null}
          {!isFinished(run.status) && report && !reviewing ? <p className="note"><span>This is a draft. The agents are still working on it.</span></p> : null}
          <div className="tools">
            {report ? <SaveButton label="Save as Markdown" onSave={() => save(fileName(`answer-${run.run_id}.md`), "text/markdown", toMarkdown(run, titles, exportNotice))} /> : null}
            {report ? <SaveButton label="Save data" onSave={() => save(fileName(`run-${run.run_id}.json`), "application/json", JSON.stringify(exportNotice ? { notice: exportNotice, ...run } : run, null, 2))} /> : null}
            {isFinished(run.status) ? <Link className="button" to={`/compare?a=${encodeURIComponent(run.run_id)}`}>Compare with another run</Link> : null}
            {run.status === "running" || run.status === "queued" ? <button onClick={() => cancel.mutate()} disabled={cancel.isPending}>Cancel the run</button> : null}
          </div>
          {cancel.error ? <ErrorNote error={cancel.error} /> : null}
        </header>
        <div className="tabs" role="tablist" aria-label="Parts of the answer">
          {tabs.map((t) => (
            <button key={t.id} role="tab" id={`tab-${t.id}`} aria-selected={t.id === tab} aria-controls="tab-panel" onClick={() => change({ tab: t.id === tabs[0]!.id ? null : t.id }, true)}>{t.label}</button>
          ))}
        </div>
        <div role="tabpanel" id="tab-panel" aria-labelledby={`tab-${tab}`}>
          {tab === "activity" ? <Activity run={run} activity={activity} /> : null}
          {context && index ? (
            <ReportView value={context}>
              {tab === "answer" ? <Answer /> : null}
              {tab === "comparison" ? context.report.tables.map((t, i) => <Comparison key={i} context={context} table={t} position={i} />) : null}
              {tab === "sources" ? (
                <ol className="sources">
                  {index.cited.map((e) => (
                    <li key={e.evidence_id}>
                      <button className="cite" aria-pressed={record === e} onClick={() => context.open(e.evidence_id)} aria-label={`Open source ${index.numbers.get(e.evidence_id)}`}>{index.numbers.get(e.evidence_id)}</button>
                      <div>
                        <p><strong>{titles.get(e.paper_id) ?? e.paper_id}</strong></p>
                        <p className="quiet">{[e.locator.label, e.locator.regions[0] && pageName(e.locator.regions[0]), `cited by ${plural(context.report.claims.filter((c) => c.evidence_ids.includes(e.evidence_id)).length, "statement")}`].filter(Boolean).join(", ")}</p>
                        <blockquote className="printed clamp">{e.quote}</blockquote>
                      </div>
                    </li>
                  ))}
                </ol>
              ) : null}
            </ReportView>
          ) : null}
        </div>
        {reviewing ? <ReviewBar report={report} edits={edits} sending={send.isPending} onSend={(decision) => send.mutate(decision)} /> : null}
      </main>
      {record && index ? (
        <EvidencePane
          record={record}
          number={index.numbers.get(record.evidence_id)}
          claim={claimId ? index.claims.get(claimId) : undefined}
          verdict={claimId ? index.verdicts.get(claimId) : undefined}
          onClose={() => change({ ev: null, claim: null })}
        />
      ) : null}
    </div>
  );
}
