import type { GraphEdge, GraphView } from "../api/types";

/** Papers are named by their id in the graph. */
export const paperEntity = (paperId: string): string => `paper:${paperId.toLowerCase()}`;

export const RELATION_NAMES: Record<GraphEdge["type"], [forward: string, backward: string]> = {
  AUTHORED_BY: ["written by", "wrote"],
  USES_MODEL: ["uses", "used by"],
  TRAINED_ON: ["trained on", "used to train"],
  EVALUATED_ON: ["evaluated on", "used to evaluate"],
  REPORTS_METRIC: ["reports", "reported for"],
  ADDRESSES_TASK: ["addresses", "addressed by"],
  CITES: ["cites", "cited by"],
  COMPARES_WITH: ["compared with", "compared with"],
  STATES_FINDING: ["states", "stated by"],
  ABOUT: ["is about", "subject of"],
};

/** The server sends at most this many relationships and does not say when it left some out. A test compares it with mari/graph/store.py. */
export const GRAPH_LIMIT = 150;

export interface Neighbour {
  id: string;
  name: string;
  type: string;
  relation: string;
  edges: GraphEdge[];
}

/** Direct neighbours of one entity, one entry for each relationship. Papers that say the same thing are counted together. */
export function neighbours(view: GraphView, centre: string): Neighbour[] {
  const entities = new Map(view.entities.map((e) => [e.entity_id, e]));
  const found = new Map<string, Neighbour>();
  for (const edge of view.edges) {
    if (edge.status !== "verified" || (edge.source_id !== centre && edge.target_id !== centre)) continue;
    const forward = edge.source_id === centre;
    const id = forward ? edge.target_id : edge.source_id;
    const relation = RELATION_NAMES[edge.type][forward ? 0 : 1];
    const key = `${relation}/${id}`;
    const known = found.get(key);
    if (known) known.edges.push(edge);
    else found.set(key, { id, name: entities.get(id)?.name ?? id, type: id.split(":")[0] ?? "", relation, edges: [edge] });
  }
  return [...found.values()].sort((a, b) => a.relation.localeCompare(b.relation) || b.edges.length - a.edges.length || a.name.localeCompare(b.name));
}
