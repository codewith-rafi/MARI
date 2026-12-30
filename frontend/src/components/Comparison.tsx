import { useState } from "react";
import { Link } from "react-router";
import { exportNotice, fileName } from "../lib/mode";
import { cellText, judgement, tableToCsv } from "../lib/report";
import type { ComparisonTable } from "../api/types";
import type { ReportContext } from "./Report";
import { Citations } from "./Report";
import { save, SaveButton, Unconfirmed, VerdictIcon } from "./ui";

const EMPTY = /^(not reported|not stated|n\/?a|-|–)$/i;
const isEmpty = (text: string) => EMPTY.test(text.trim());
const same = (texts: string[]) => new Set(texts.map((t) => t.trim().toLowerCase())).size <= 1;

/** One table of the answer. Rows and columns can be swapped, and what does not differ can be hidden. */
export function Comparison({ context, table, position }: { context: ReportContext; table: ComparisonTable; position: number }) {
  const [bySubject, setBySubject] = useState(true);
  const [differencesOnly, setDifferencesOnly] = useState(false);
  const { index, report, run } = context;
  const columns = table.columns.map((name, i) => ({ name, i })).filter(({ i }) => !differencesOnly || !same(table.rows.map((r) => (r.cells[i] ? cellText(r.cells[i]) : ""))));

  const cell = (row: ComparisonTable["rows"][number], i: number, key: string | number) => {
    const value = row.cells[i];
    if (!value) return <td key={key} />;
    const claim = value.claim_id ? index.claims.get(value.claim_id) : undefined;
    const label = claim && report.verdicts.length ? judgement(index.verdicts.get(claim.claim_id), claim) : null;
    const text = cellText(value);
    return (
      <td key={key} className={!claim && ((value.state && value.state !== "value") || isEmpty(text)) ? "missing" : undefined}>
        {label && label !== "supported" && label !== "unconfirmed" ? <VerdictIcon label={label} named /> : null} {text} {claim ? <Citations claim={claim} /> : null}{claim?.unconfirmed_reading ? <Unconfirmed /> : null}
      </td>
    );
  };
  const subject = (row: ComparisonTable["rows"][number], scope: "row" | "col", key?: number) => (
    <th key={key} scope={scope}>
      {row.subject}
      {row.paper_id ? <Link className="paper-id" to={`/papers/${row.paper_id}`}>{row.paper_id}</Link> : null}
    </th>
  );

  return (
    <section className="comparison">
      <h2>{table.title}</h2>
      <div className="tools">
        <button aria-pressed={differencesOnly} onClick={() => setDifferencesOnly(!differencesOnly)}>Only what differs</button>
        <button aria-pressed={!bySubject} onClick={() => setBySubject(!bySubject)}>Swap rows and columns</button>
        <SaveButton label="Save as CSV" onSave={() => save(fileName(`comparison-${position + 1}.csv`), "text/csv", tableToCsv(run, position, exportNotice))} />
      </div>
      {columns.length === 0 ? (
        <p className="quiet">Every column has the same value for all of them.</p>
      ) : (
        <div className="scroll-x" tabIndex={0} role="region" aria-label={table.title}>
          <table className="grid">
            {bySubject ? (
              <>
                <thead><tr><td />{columns.map((c) => <th key={c.i} scope="col">{c.name}</th>)}</tr></thead>
                <tbody>{table.rows.map((row, r) => <tr key={r}>{subject(row, "row")}{columns.map((c) => cell(row, c.i, c.i))}</tr>)}</tbody>
              </>
            ) : (
              <>
                <thead><tr><td />{table.rows.map((row, r) => subject(row, "col", r))}</tr></thead>
                <tbody>{columns.map((c) => <tr key={c.i}><th scope="row">{c.name}</th>{table.rows.map((row, r) => cell(row, c.i, r))}</tr>)}</tbody>
              </>
            )}
          </table>
        </div>
      )}
    </section>
  );
}
