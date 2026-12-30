import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { Link, useSearchParams } from "react-router";
import { api } from "../api/client";
import { ErrorNote, Loading, Page } from "../components/ui";
import { plural } from "../lib/format";
import { GRAPH_LIMIT, type Neighbour, neighbours } from "../lib/graph";

const DRAWN = 14;
const cut = (text: string, length: number) => (text.length > length ? `${text.slice(0, length - 1)}…` : text);

/** The centre on the left, its neighbours on the right, grouped by relationship. */
function Diagram({ name, items, onOpen }: { name: string; items: Neighbour[]; onOpen: (id: string) => void }) {
  const shown = items.slice(0, DRAWN);
  const row = 34;
  const height = Math.max(120, shown.length * row + 20);
  const middle = height / 2;
  return (
    <svg className="graph" viewBox={`0 0 760 ${height}`} role="group" aria-label={`Relationships of ${name}`}>
      {shown.map((n, i) => {
        const y = 10 + row / 2 + i * row + (height - 20 - shown.length * row) / 2;
        const first = shown.findIndex((s) => s.relation === n.relation) === i;
        return (
          <g key={`${n.relation}/${n.id}`}>
            <path d={`M190 ${middle} C 270 ${middle}, 270 ${y}, 330 ${y} L 500 ${y}`} />
            {first ? <text className="relation" x="338" y={y - 6}>{n.relation}</text> : null}
            <a href="#" onClick={(e) => (e.preventDefault(), onOpen(n.id))} aria-label={`${n.relation} ${n.name}. Show its relationships`}>
              <rect className={`node node-${n.type}`} x="500" y={y - 13} width="250" height="26" rx="5" />
              <text x="512" y={y + 4.5}>{cut(n.name, 34)}</text>
            </a>
          </g>
        );
      })}
      <rect className="node centre" x="6" y={middle - 20} width="184" height="40" rx="6" />
      <text className="centre" x="98" y={middle + 5} textAnchor="middle">{cut(name, 22)}</text>
    </svg>
  );
}

export function GraphPage() {
  const [params, setParams] = useSearchParams();
  const centre = params.get("entity") ?? "";
  const search = params.get("q") ?? "";
  const [name, setName] = useState(search);
  const found = useQuery({ queryKey: ["entities", search], queryFn: ({ signal }) => api.findEntities(search, signal), enabled: !!search });
  const graph = useQuery({ queryKey: ["graph", centre], queryFn: ({ signal }) => api.graph(centre, 1, signal), enabled: !!centre });
  const open = (id: string) => setParams({ entity: id });
  const entity = graph.data?.entities.find((e) => e.entity_id === centre);
  const full = (graph.data?.edges.length ?? 0) >= GRAPH_LIMIT;
  const items = graph.data ? neighbours(graph.data, centre) : [];

  return (
    <Page title="Knowledge graph">
      <h1>Knowledge graph</h1>
      <p>What the papers say about models, datasets, tasks and metrics. Every relationship opens the passage that states it.</p>
      <form className="tools" role="search" onSubmit={(e) => (e.preventDefault(), name.trim() && setParams({ q: name.trim() }))}>
        <input type="search" aria-label="Name" placeholder="A model, dataset, task or metric, e.g. MIMIC-CXR" maxLength={200} value={name} onChange={(e) => setName(e.target.value)} />
        <button className="primary">Search</button>
      </form>
      {found.isFetching && !found.data ? <Loading label="Searching" /> : null}
      {found.error ? <ErrorNote error={found.error} retry={() => void found.refetch()} /> : null}
      {found.data ? (
        found.data.matches.length ? (
          <ul className="papers">
            {found.data.matches.map(({ entity: e }) => (
              <li key={e.entity_id}>
                <Link to={`/graph?entity=${encodeURIComponent(e.entity_id)}`}>{e.name}</Link>
                <p className="quiet">{e.type}{e.aliases?.length ? `, also called ${e.aliases.slice(0, 4).join(", ")}` : ""}{e.paper_ids?.length ? `. In ${plural(e.paper_ids.length, "paper")}` : ""}</p>
              </li>
            ))}
          </ul>
        ) : <p className="note"><span>Nothing in the graph is called “{search}”. Try another spelling or a shorter name.</span></p>
      ) : null}
      {graph.isFetching && !graph.data ? <Loading label="Loading relationships" /> : null}
      {graph.error ? <ErrorNote error={graph.error} retry={() => void graph.refetch()} /> : null}
      {graph.data && !entity ? <p className="note"><span>The graph has nothing with the id {centre}. Search for its name instead.</span></p> : null}
      {entity ? (
        <section>
          <h2>{entity.name}</h2>
          <p className="quiet">{entity.type}{entity.aliases?.length ? `, also called ${entity.aliases.join(", ")}` : ""}. Mentioned in {plural(entity.paper_ids?.length ?? 0, "paper")}.</p>
          {full ? <p className="note"><span>Only {GRAPH_LIMIT} relationships are loaded, so some of {entity.name} may be missing here.</span></p> : null}
          {items.length ? (
            <>
              <div className="scroll-x"><Diagram name={entity.name} items={items} onOpen={open} /></div>
              {items.length > DRAWN ? <p className="quiet">The drawing shows {DRAWN} of {items.length} relationships. The table has {full ? "every one that was loaded" : "all of them"}.</p> : null}
              <div className="scroll-x" tabIndex={0} role="region" aria-label="Relationships">
                <table className="grid">
                  <thead><tr><th>Relationship</th><th>Name</th><th>Reported value</th><th>Stated in</th></tr></thead>
                  <tbody>
                    {items.flatMap((n) => n.edges.map((edge) => (
                      <tr key={edge.edge_id}>
                        <td>{n.relation}</td>
                        <td><button className="text" onClick={() => open(n.id)}>{n.name}</button></td>
                        <td>{edge.result ? `${edge.result.raw_text}${edge.result.split ? `, ${edge.result.split} split` : ""}${edge.result.dataset_id ? `, ${edge.result.dataset_id.split(":")[1]}` : ""}` : ""}</td>
                        <td>
                          {edge.evidence_ids?.length
                            ? edge.evidence_ids.map((id) => <Link key={id} to={`/papers/${edge.paper_id}?ev=${id}`}>{edge.paper_id}</Link>)
                            : <><Link to={`/papers/${edge.paper_id}`}>{edge.paper_id}</Link> <span className="quiet">publisher data</span></>}
                        </td>
                      </tr>
                    )))}
                  </tbody>
                </table>
              </div>
            </>
          ) : <p className="quiet">No verified relationship is recorded for it.</p>}
        </section>
      ) : null}
    </Page>
  );
}
