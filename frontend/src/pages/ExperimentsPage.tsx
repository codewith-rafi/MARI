import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { api } from "../api/client";
import type { ExperimentOverview, MetricEstimate, PairedDifference } from "../api/types";
import { ErrorNote, Loading, Page } from "../components/ui";
import { humanise } from "../lib/format";
import { metricInfo, niceTicks, showValue, sortMetrics } from "../lib/metrics";

const W = 640;
const LEFT = 64;
const RIGHT = 150;
const ROW = 30;

interface Row {
  id: string;
  name: string;
  n: number;
  value: number;
  low?: number | null;
  high?: number | null;
}

/** Dots with confidence intervals. One measure, one axis, one colour: the row says which configuration it is. */
function Intervals({ rows, metric, difference = false }: { rows: Row[]; metric: string; difference?: boolean }) {
  const [active, setActive] = useState<string | null>(null);
  const info = metricInfo(metric);
  const all = rows.flatMap((r) => [r.value, r.low ?? r.value, r.high ?? r.value]);
  const ticks = niceTicks(difference ? Math.min(0, ...all) : 0, Math.max(difference ? 0 : info.share ? 1 : 0, ...all));
  const from = ticks[0]!;
  const to = ticks.at(-1)!;
  const x = (v: number) => LEFT + ((v - from) / (to - from || 1)) * (W - LEFT - RIGHT);
  const height = rows.length * ROW + 34;
  const shown = rows.find((r) => r.id === active);
  return (
    <div className="intervals">
      <svg viewBox={`0 0 ${W} ${height}`} role="group" aria-label={`${info.name}${difference ? ", difference" : ""}`}>
        {ticks.map((t) => (
          <g key={t}>
            <line className={difference && t === 0 ? "zero" : "gridline"} x1={x(t)} x2={x(t)} y1={6} y2={height - 24} />
            <text className="tick" x={x(t)} y={height - 8} textAnchor="middle">{showValue(t, metric, difference)}</text>
          </g>
        ))}
        {rows.map((r, i) => {
          const y = 6 + ROW / 2 + i * ROW;
          const unclear = difference && r.low != null && r.high != null && r.low <= 0 && r.high >= 0;
          return (
            <g
              key={r.id} className={`interval${unclear ? " unclear" : ""}${active === r.id ? " active" : ""}`} tabIndex={0} role="img" aria-label={describe(r, metric, difference)}
              onPointerEnter={() => setActive(r.id)} onPointerLeave={() => setActive(null)} onFocus={() => setActive(r.id)} onBlur={() => setActive(null)}
            >
              <rect className="hit" x={0} y={y - ROW / 2} width={W} height={ROW} />
              <text className="row-name" x={LEFT - 12} y={y + 4.5} textAnchor="end">{r.id}</text>
              {r.low != null && r.high != null ? <line className="range" x1={x(r.low)} x2={x(r.high)} y1={y} y2={y} /> : null}
              <circle cx={x(r.value)} cy={y} r={5} />
              <text className="value" x={W - RIGHT + 14} y={y + 4.5}>{showValue(r.value, metric, difference)}</text>
              <text className="tick" x={W} y={y + 4.5} textAnchor="end">n={r.n}</text>
            </g>
          );
        })}
      </svg>
      <p className="readout" aria-live="off">{shown ? describe(shown, metric, difference) : " "}</p>
    </div>
  );
}

const describe = (r: Row, metric: string, difference: boolean) =>
  `${r.name}: ${showValue(r.value, metric, difference)}${r.low != null && r.high != null ? `, 95% interval ${showValue(r.low, metric, difference)} to ${showValue(r.high, metric, difference)}` : ", no interval"}, ${r.n} questions`;

function Metric({ metric, data }: { metric: string; data: ExperimentOverview }) {
  const [group, setGroup] = useState("all");
  const [asTable, setAsTable] = useState(false);
  const info = metricInfo(metric);
  const groups = [...new Set(data.experiments.flatMap((e) => (e.metrics ?? []).filter((m) => m.metric === metric).map((m) => m.group ?? "all")))].sort((a, b) => Number(b === "all") - Number(a === "all"));
  const chosen = groups.includes(group) ? group : groups[0] ?? "all";
  const rows: Row[] = data.experiments.flatMap((e) => {
    const m: MetricEstimate | undefined = e.metrics?.find((m) => m.metric === metric && (m.group ?? "all") === chosen);
    return m ? [{ id: e.experiment_id, name: `${e.experiment_id}, ${e.name}`, n: m.n, value: m.value, low: m.ci_low, high: m.ci_high }] : [];
  });
  const differences: Row[] = (data.differences ?? []).filter((d: PairedDifference) => d.metric === metric).map((d) => ({ id: `${d.experiment_id}−${d.baseline_id}`, name: `${d.experiment_id} minus ${d.baseline_id}`, n: d.n, value: d.difference, low: d.ci_low, high: d.ci_high }));
  const counts = [...new Set(rows.map((r) => r.n))];
  const uneven = counts.length > 1;
  // Differences exist only over all questions. Beside one group they would be read as differences within that group.
  const compared = chosen === "all" ? differences : [];
  const table = (title: string, items: Row[], difference: boolean) => (
    <table className="grid">
      <caption>{title}</caption>
      <thead><tr><th>Configuration</th><th className="number">Value</th><th className="number">95% interval</th><th className="number">Questions</th></tr></thead>
      <tbody>{items.map((r) => <tr key={r.id}><th scope="row">{r.name}</th><td className="number">{showValue(r.value, metric, difference)}</td><td className="number">{r.low != null && r.high != null ? `${showValue(r.low, metric, difference)} to ${showValue(r.high, metric, difference)}` : "none"}</td><td className="number">{r.n}</td></tr>)}</tbody>
    </table>
  );
  return (
    <section className="metric">
      <h2>{info.name}</h2>
      <p className="quiet">{info.meaning ? `${info.meaning} ` : ""}{info.better ? `${info.better === "higher" ? "Higher" : "Lower"} is better. ` : ""}{counts.length === 1 ? `${counts[0]} questions for each configuration.` : ""}{chosen !== "all" ? " Groups are small, so read these as a description, not a test." : ""}</p>
      {uneven ? <p className="note"><span>These values rest on different numbers of questions, from {Math.min(...counts)} to {Math.max(...counts)}, so they cannot be compared directly{compared.length ? "; the changes below use only questions that both answered" : ""}.</span></p> : null}
      <div className="tools">
        {groups.length > 1 ? <label>Questions <select value={chosen} onChange={(e) => setGroup(e.target.value)}>{groups.map((g) => <option key={g} value={g}>{g === "all" ? "All" : humanise(g)}</option>)}</select></label> : null}
        <button aria-pressed={asTable} onClick={() => setAsTable(!asTable)}>Show as table</button>
      </div>
      {asTable ? (
        <div className="scroll-x">{table("Results", rows, false)}{compared.length ? table("Change from the configuration it is compared with", compared, true) : null}</div>
      ) : (
        <>
          <Intervals rows={rows} metric={metric} />
          {compared.length ? (
            <>
              <h3>Change from the configuration it is compared with</h3>
              <p className="quiet">Same questions in both. A hollow dot means the interval includes zero, so the data do not show a difference.</p>
              <Intervals rows={compared} metric={metric} difference />
            </>
          ) : null}
        </>
      )}
    </section>
  );
}

export function ExperimentsPage() {
  const query = useQuery({ queryKey: ["experiments"], queryFn: ({ signal }) => api.experiments(signal) });
  const data = query.data;
  const metrics = sortMetrics([...new Set(data?.experiments.flatMap((e) => (e.metrics ?? []).map((m) => m.metric)))]);
  return (
    <Page title="Experiments" wide>
      <h1>Experiments</h1>
      <p>E1 to E6 each add one part to the configuration before, so a change in the result can be traced to that part. S1 gives the work of all five agents to a single one.</p>
      {query.error ? <ErrorNote error={query.error} retry={() => void query.refetch()} /> : null}
      {query.isPending ? <Loading label="Loading experiments" /> : null}
      {data ? (
        <>
          <div className="scroll-x" tabIndex={0} role="region" aria-label="Configurations">
            <table className="grid">
              <thead><tr><th>Configuration</th><th>Question it answers</th><th>Compared with</th><th className="number">Questions done</th></tr></thead>
              <tbody>{data.experiments.map((e) => <tr key={e.experiment_id}><th scope="row">{e.experiment_id}: {e.name}</th><td>{e.tests}</td><td>{e.compare_with ?? ""}</td><td className="number">{e.questions_done}</td></tr>)}</tbody>
            </table>
          </div>
          {metrics.length ? <div className="metrics">{metrics.map((m) => <Metric key={m} metric={m} data={data} />)}</div> : <p className="note"><span>There are no results yet. Charts appear here once the experiments have been run and scored.</span></p>}
        </>
      ) : null}
    </Page>
  );
}
