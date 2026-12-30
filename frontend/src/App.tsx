import { MutationCache, QueryCache, QueryClient, QueryClientProvider, useQuery } from "@tanstack/react-query";
import { Component, lazy, type ReactNode, Suspense, useEffect, useRef, useState } from "react";
import { createBrowserRouter, Link, NavLink, Outlet, RouterProvider, ScrollRestoration, useRouteError } from "react-router";
import { api, RequestError, setToken } from "./api/client";
import { ErrorNote, Loading, Page } from "./components/ui";
import { humanise } from "./lib/format";
import { SAMPLE, SAMPLE_NOTICE } from "./lib/mode";
import { AskPage } from "./pages/AskPage";
import { RunsPage } from "./pages/RunsPage";

const RunPage = lazy(() => import("./pages/RunPage").then((m) => ({ default: m.RunPage })));
const PapersPage = lazy(() => import("./pages/PapersPage").then((m) => ({ default: m.PapersPage })));
const PaperPage = lazy(() => import("./pages/PaperPage").then((m) => ({ default: m.PaperPage })));
const GraphPage = lazy(() => import("./pages/GraphPage").then((m) => ({ default: m.GraphPage })));
const ExperimentsPage = lazy(() => import("./pages/ExperimentsPage").then((m) => ({ default: m.ExperimentsPage })));
const ComparePage = lazy(() => import("./pages/ComparePage").then((m) => ({ default: m.ComparePage })));

let askForToken = () => {};
const onError = (error: unknown) => {
  if (error instanceof RequestError && error.status === 401) askForToken();
};
const client = new QueryClient({
  queryCache: new QueryCache({ onError }),
  mutationCache: new MutationCache({ onError }),
  defaultOptions: {
    queries: {
      staleTime: 5000,
      // Asking again cannot fix a refused request, only an unreachable server.
      retry: (failures, error) => failures < 2 && error instanceof RequestError && error.status === 0,
      networkMode: "always",
    },
    mutations: { networkMode: "always" },
  },
});

function TokenDialog() {
  const dialog = useRef<HTMLDialogElement>(null);
  const [value, setValue] = useState("");
  useEffect(() => {
    askForToken = () => dialog.current && !dialog.current.open && dialog.current.showModal();
    return () => {
      askForToken = () => {};
    };
  }, []);
  return (
    <dialog ref={dialog} aria-labelledby="token-title">
      <form method="dialog" onSubmit={() => { setToken(value); setValue(""); void client.resetQueries(); }}>
        <h2 id="token-title">Access token</h2>
        <p>The server asks for a token. It is the value of MARI_API_TOKEN in the server's .env file. This browser will remember it.</p>
        <input type="password" autoComplete="off" aria-label="Access token" value={value} onChange={(e) => setValue(e.target.value)} />
        <div className="tools"><button className="primary" disabled={!value.trim()}>Continue</button></div>
      </form>
    </dialog>
  );
}

const SERVICE_NAMES: Record<string, string> = { database: "Database", qdrant: "Passage search (Qdrant)", neo4j: "Knowledge graph (Neo4j)", agents: "Agents" };

function Health() {
  const { data, error } = useQuery({ queryKey: ["health"], queryFn: ({ signal }) => api.health(signal), refetchInterval: 30_000 });
  const down = data?.services.filter((s) => !s.ok) ?? [];
  const text = error ? "Server not reachable" : !data ? "Checking…" : down.length ? `${down.length} of ${data.services.length} services down` : "All services running";
  return (
    <details className={`health${error || down.length ? " down" : data ? " up" : ""}`}>
      <summary>{text}</summary>
      <div className="popover">
        {error ? <p>Start the API, then this page reconnects by itself.</p> : null}
        <ul>{data?.services.map((s) => <li key={s.name} className={s.ok ? "up" : "down"}>{SERVICE_NAMES[s.name] ?? humanise(s.name)}: {s.ok ? "running" : "not running"}</li>)}</ul>
      </div>
    </details>
  );
}

function Shell() {
  return (
    <>
      <a className="skip" href="#content">Skip to the content</a>
      {SAMPLE ? <div className="sample-banner" role="note"><strong>{SAMPLE_NOTICE}</strong></div> : null}
      <header className="top">
        <Link to="/" className="brand"><span aria-hidden className="mark" />MARI</Link>
        <nav aria-label="Main">
          <NavLink to="/" end>Ask</NavLink>
          <NavLink to="/runs">Answers</NavLink>
          <NavLink to="/papers">Papers</NavLink>
          <NavLink to="/graph">Knowledge graph</NavLink>
          <NavLink to="/compare">Compare runs</NavLink>
          <NavLink to="/experiments">Experiments</NavLink>
        </nav>
        <Health />
      </header>
      <div id="content" tabIndex={-1}>
        <Suspense fallback={<main className="page"><Loading label="Loading" /></main>}><Outlet /></Suspense>
        {SAMPLE ? <div className="sample-mark" aria-hidden /> : null}
      </div>
      {SAMPLE ? <div className="sample-frame" aria-hidden /> : null}
      <ScrollRestoration />
      <TokenDialog />
    </>
  );
}

function RouteError() {
  return <Page title="Error"><h1>This page could not be shown</h1><ErrorNote error={useRouteError()} retry={() => location.reload()} /></Page>;
}

/** The last safety net, for an error outside the pages. */
class Boundary extends Component<{ children: ReactNode }, { error: unknown }> {
  override state = { error: null as unknown };
  static getDerivedStateFromError(error: unknown) {
    return { error };
  }
  override render() {
    return this.state.error ? <main className="page"><ErrorNote error={this.state.error} retry={() => location.reload()} /></main> : this.props.children;
  }
}

const router = createBrowserRouter([
  {
    element: <Shell />,
    children: [
      {
        errorElement: <RouteError />,
        children: [
          { path: "/", element: <AskPage /> },
          { path: "/runs", element: <RunsPage /> },
          { path: "/runs/:runId", element: <RunPage /> },
          { path: "/papers", element: <PapersPage /> },
          { path: "/papers/:paperId", element: <PaperPage /> },
          { path: "/graph", element: <GraphPage /> },
          { path: "/compare", element: <ComparePage /> },
          { path: "/experiments", element: <ExperimentsPage /> },
          { path: "*", element: <Page title="Not found"><h1>There is no page here</h1><p><Link to="/">Ask a question</Link></p></Page> },
        ],
      },
    ],
  },
]);

export function App() {
  return (
    <Boundary>
      <QueryClientProvider client={client}>
        <RouterProvider router={router} />
      </QueryClientProvider>
    </Boundary>
  );
}
