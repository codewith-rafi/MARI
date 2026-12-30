/** The only place that talks to the server. */
import type {
  CreateRunRequest,
  EntityMatches,
  EvidenceRecord,
  ExperimentOverview,
  GraphView,
  HealthResponse,
  PageContent,
  PaperDetail,
  PaperList,
  ReviewRequest,
  RunDetail,
  RunList,
} from "./types";

const TOKEN_KEY = "mari.token";

export class RequestError extends Error {
  constructor(
    readonly status: number,
    readonly code: string,
    message: string,
  ) {
    super(message);
  }
}

type Transport = (path: string, init?: RequestInit) => Promise<Response>;
let transport: Transport = (path, init) => fetch(path, init);

/** Used by sample mode and by tests to answer requests without a server. */
export function setTransport(next: Transport): void {
  transport = next;
}

let token = "";
try {
  token = localStorage.getItem(TOKEN_KEY) ?? "";
} catch {
  // Storage can be blocked. The token then lasts until the page is reloaded.
}

export function setToken(value: string): void {
  token = value.trim();
  try {
    if (token) localStorage.setItem(TOKEN_KEY, token);
    else localStorage.removeItem(TOKEN_KEY);
  } catch {
    // See above.
  }
}

export const authHeaders = (): Record<string, string> => (token ? { Authorization: `Bearer ${token}` } : {});

export async function request(path: string, init: RequestInit = {}): Promise<Response> {
  let response: Response;
  try {
    response = await transport(path, { ...init, headers: { ...authHeaders(), ...(init.headers as Record<string, string>) } });
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError") throw error;
    throw new RequestError(0, "unreachable", "The server did not answer. Check that the API is running.");
  }
  if (response.ok) return response;
  const body = await response.json().catch(() => null);
  if (typeof body?.message === "string") throw new RequestError(response.status, body.code, body.message);
  if (Array.isArray(body?.detail)) {
    const text = body.detail.map((d: { loc?: unknown[]; msg?: string }) => `${d.loc?.at(-1)}: ${d.msg}`).join("; ");
    throw new RequestError(response.status, "invalid", `The server refused the request. ${text}`);
  }
  // A proxy in front of a stopped API answers with an empty 500, 502 or 504.
  if (response.status >= 500) throw new RequestError(response.status, "unreachable", "The server did not answer. Check that the API is running.");
  throw new RequestError(response.status, "error", `The server answered with status ${response.status}.`);
}

const get = async <T>(path: string, signal?: AbortSignal): Promise<T> => (await request(path, { signal })).json();
const post = async <T>(path: string, body?: unknown): Promise<T> =>
  (
    await request(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: body === undefined ? undefined : JSON.stringify(body),
    })
  ).json();
const id = encodeURIComponent;

export const api = {
  health: (signal?: AbortSignal) => get<HealthResponse>("/api/health", signal),
  runs: (limit: number, offset: number, signal?: AbortSignal) => get<RunList>(`/api/runs?limit=${limit}&offset=${offset}`, signal),
  run: (runId: string, signal?: AbortSignal) => get<RunDetail>(`/api/runs/${id(runId)}`, signal),
  createRun: (body: CreateRunRequest) => post<RunDetail>("/api/runs", body),
  review: (runId: string, body: ReviewRequest) => post<RunDetail>(`/api/runs/${id(runId)}/review`, body),
  cancel: (runId: string) => post<RunDetail>(`/api/runs/${id(runId)}/cancel`),
  papers: (query: string, limit: number, offset: number, signal?: AbortSignal) =>
    get<PaperList>(`/api/papers?query=${id(query)}&limit=${limit}&offset=${offset}`, signal),
  paper: (paperId: string, signal?: AbortSignal) => get<PaperDetail>(`/api/papers/${id(paperId)}`, signal),
  page: (paperId: string, page: number, signal?: AbortSignal) => get<PageContent>(`/api/papers/${id(paperId)}/pages/${page}`, signal),
  evidence: (evidenceId: string, signal?: AbortSignal) => get<EvidenceRecord>(`/api/evidence/${id(evidenceId)}`, signal),
  findEntities: (name: string, signal?: AbortSignal) => get<EntityMatches>(`/api/graph?query=${id(name)}`, signal),
  graph: (entityId: string, hops: number, signal?: AbortSignal) => get<GraphView>(`/api/graph/${id(entityId)}?hops=${hops}`, signal),
  experiments: (signal?: AbortSignal) => get<ExperimentOverview>("/api/experiments", signal),
  image: async (elementId: string, signal?: AbortSignal) => (await request(`/api/elements/${id(elementId)}/image`, { signal })).blob(),
  pdf: async (paperId: string, signal?: AbortSignal) => (await request(`/api/papers/${id(paperId)}/pdf`, { signal })).arrayBuffer(),
};
