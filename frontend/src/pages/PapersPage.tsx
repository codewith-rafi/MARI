import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { useDeferredValue } from "react";
import { Link, useSearchParams } from "react-router";
import { api } from "../api/client";
import { Pager } from "../components/Pager";
import { ErrorNote, Loading, Page } from "../components/ui";
import { authors, plural } from "../lib/format";

const SIZE = 50;
export function PapersPage() {
  const [params, setParams] = useSearchParams();
  const text = params.get("q") ?? "";
  const offset = Number(params.get("from")) || 0;
  const query = useDeferredValue(text.trim());
  const papers = useQuery({ queryKey: ["papers", query, SIZE, offset], queryFn: ({ signal }) => api.papers(query, SIZE, offset, signal), placeholderData: keepPreviousData });
  return (
    <Page title="Papers">
      <h1>Papers</h1>
      <input type="search" placeholder="Title or author" aria-label="Find a paper" value={text} onChange={(e) => setParams(e.target.value ? { q: e.target.value } : {}, { replace: true })} />
      {papers.error ? <ErrorNote error={papers.error} retry={() => void papers.refetch()} /> : null}
      {papers.isPending ? <Loading label="Loading papers" /> : null}
      {papers.data ? (
        <>
          <p className="quiet">{papers.data.total ? plural(papers.data.total, "paper") : query ? "No paper matches." : "No papers have been added yet."}</p>
          <ul className="papers">
            {papers.data.papers.map((p) => (
              <li key={p.paper_id}>
                <Link to={`/papers/${p.paper_id}`}>{p.title}</Link>
                <p className="quiet">{authors(p.authors ?? [])}. {[p.journal, p.year].filter(Boolean).join(", ")}. {plural(p.pages, "page")}, {plural(p.figures, "figure")}, {plural(p.tables, "table")}. {p.license}</p>
              </li>
            ))}
          </ul>
          <Pager offset={offset} size={SIZE} total={papers.data.total} onMove={(from) => setParams({ ...(text ? { q: text } : {}), ...(from ? { from: String(from) } : {}) })} />
        </>
      ) : null}
    </Page>
  );
}
