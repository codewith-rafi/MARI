import { useQuery } from "@tanstack/react-query";
import { useMemo } from "react";
import { Link, useParams, useSearchParams } from "react-router";
import { api } from "../api/client";
import { SourceText, usePaper } from "../components/Evidence";
import { PdfViewer, type PdfTarget } from "../components/PdfViewer";
import { Crop, ErrorNote, Loading, useTitle } from "../components/ui";
import { pageName } from "../lib/format";
import { paperEntity } from "../lib/graph";

/** One paper. The address says what to show: ?ev= a cited passage, ?el= a figure or table, ?page= a page. */
export function PaperPage() {
  const { paperId = "" } = useParams();
  const [params, setParams] = useSearchParams();
  const paper = usePaper(paperId);
  useTitle(paper.data?.title ?? paperId);
  const evidenceId = params.get("ev");
  const elementId = params.get("el");
  const page = Number(params.get("page")) || null;
  const evidence = useQuery({ queryKey: ["evidence", evidenceId], queryFn: ({ signal }) => api.evidence(evidenceId!, signal), enabled: !!evidenceId, staleTime: Infinity });

  const target = useMemo<PdfTarget | undefined>(() => {
    if (evidenceId) return evidence.data?.paper_id === paperId ? { key: evidenceId, regions: evidence.data.locator.regions, quote: evidence.data.quote } : undefined;
    const element = paper.data?.visuals.find((v) => v.element_id === elementId);
    if (element) return { key: element.element_id, regions: [element.region] };
    return page ? { key: `page-${page}`, regions: [{ page, bbox: { x0: 0, y0: 0, x1: 0, y1: 0 } }] } : undefined;
  }, [evidenceId, evidence.data, elementId, page, paper.data, paperId]);

  if (!paper.data) return <main className="page">{paper.error ? <ErrorNote error={paper.error} retry={() => void paper.refetch()} /> : <Loading label="Loading the paper" />}</main>;
  const p = paper.data;
  return (
    <div className="split paper">
      <main className="page">
        <h1>{p.title}</h1>
        <p className="quiet">{(p.authors ?? []).join(", ")}</p>
        <p className="quiet">{p.journal || p.year ? `${[p.journal, p.year].filter(Boolean).join(", ")}. ` : ""}Licence: {p.license}{p.derivatives_allowed === false ? " (no adapted versions allowed)" : ""}.</p>
        <p className="facts">
          <span>{p.paper_id}</span>
          <Link to={`/graph?entity=${paperEntity(p.paper_id)}`}>In the knowledge graph</Link>
          {p.landing_page && /^https?:/i.test(p.landing_page) ? <a href={p.landing_page} target="_blank" rel="noreferrer">Publisher page</a> : null}
          {p.doi ? <a href={`https://doi.org/${encodeURI(p.doi)}`} target="_blank" rel="noreferrer">doi:{p.doi}</a> : null}
        </p>
        {evidence.error ? <ErrorNote error={evidence.error} /> : null}
        {evidence.data ? <section><h2>Cited passage</h2><p className="quiet">{[evidence.data.locator.label, evidence.data.locator.regions[0] && pageName(evidence.data.locator.regions[0])].filter(Boolean).join(", ")}</p><SourceText record={evidence.data} /></section> : null}
        <h2>Figures and tables</h2>
        {p.visuals.length === 0 ? <p className="quiet">None were found in this paper.</p> : null}
        <ul className="visuals">
          {p.visuals.map((v) => (
            <li key={v.element_id}>
              <button className="figure" aria-pressed={elementId === v.element_id} onClick={() => setParams({ el: v.element_id }, { replace: true })}>
                <Crop elementId={v.element_id} alt="" />
                <span><strong>{v.label ?? "No label"}</strong>, {pageName(v.region)}</span>
              </button>
              {v.caption ? <p className="printed clamp">{v.caption}</p> : null}
            </li>
          ))}
        </ul>
      </main>
      <aside className="evidence" aria-label="Original PDF"><PdfViewer key={paperId} paperId={paperId} target={target} /></aside>
    </div>
  );
}
