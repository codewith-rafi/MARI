import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { Link } from "react-router";
import { api } from "../api/client";
import type { RunSummary } from "../api/types";
import { Pager } from "../components/Pager";
import { ErrorNote, Loading, Page, StatusMark } from "../components/ui";
import { when } from "../lib/format";

export function RunTable({ runs }: { runs: RunSummary[] }) {
  if (!runs.length) return <p className="quiet">No questions have been asked yet.</p>;
  return (
    <ul className="runs">
      {runs.map((r) => (
        <li key={r.run_id}>
          <Link to={`/runs/${encodeURIComponent(r.run_id)}`}>{r.question}</Link>
          <p className="facts"><StatusMark status={r.status} answer={r.answer_status} /><span>{r.experiment_id}</span><span>{when(r.created_at)}</span></p>
        </li>
      ))}
    </ul>
  );
}

const SIZE = 25;
export function RunsPage() {
  const [offset, setOffset] = useState(0);
  const runs = useQuery({ queryKey: ["runs", SIZE, offset], queryFn: ({ signal }) => api.runs(SIZE, offset, signal), placeholderData: keepPreviousData });
  return (
    <Page title="Answers">
      <h1>Answers</h1>
      {runs.error ? <ErrorNote error={runs.error} retry={() => void runs.refetch()} /> : null}
      {runs.isPending ? <Loading label="Loading answers" /> : null}
      {runs.data ? <><RunTable runs={runs.data.runs} /><Pager offset={offset} size={SIZE} total={runs.data.total} onMove={setOffset} /></> : null}
    </Page>
  );
}
