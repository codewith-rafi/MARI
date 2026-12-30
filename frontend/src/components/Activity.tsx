import { AlertTriangle, Check, CircleSlash, Loader, RotateCw, X } from "lucide-react";
import type { AgentRole, ResearchPlan, RunDetail } from "../api/types";
import { count, duration, humanise, plural, ROLE_NAMES, usage } from "../lib/format";
import { type Activity as RunActivity, rejection, type Step } from "../lib/run-state";

const ICONS = { running: Loader, retrying: RotateCw, finished: Check, failed: X, stopped: CircleSlash };
const STATE_NAMES = { running: "running", retrying: "trying again", finished: "finished", failed: "failed", stopped: "stopped" };

function StepLine({ step }: { step: Step }) {
  const Icon = ICONS[step.state];
  const time = step.endedAt ? duration(Date.parse(step.endedAt) - Date.parse(step.startedAt)) : null;
  return (
    <li className={`step step-${step.state}`}>
      <Icon className={step.state === "running" || step.state === "retrying" ? "turning" : undefined} aria-label={STATE_NAMES[step.state]} />
      <div>
        <strong>{ROLE_NAMES[step.role]}</strong>{step.node === step.role ? null : ` ${humanise(step.node).toLowerCase()}`}
        {step.subQuestionId ? <span className="part">part {Number(step.subQuestionId.slice(3))}</span> : null}
        {step.message ? <p className="quiet">{step.message}</p> : null}
      </div>
      {time ? <span className="number quiet">{time}</span> : null}
    </li>
  );
}

const SHORT = 140;

function Arguments({ values }: { values: Record<string, unknown> }) {
  const text = Object.entries(values).map(([k, v]) => `${k}: ${typeof v === "string" ? v : JSON.stringify(v)}`).join("; ");
  if (text.length <= SHORT * 1.5) return text;
  return (
    <details>
      <summary>{text.slice(0, SHORT)}…</summary>
      {text}
    </details>
  );
}

const NEEDS: Record<string, string> = { text: "passages", table: "tables", figure: "figures", graph: "knowledge graph" };

function Plan({ plan }: { plan: ResearchPlan }) {
  return (
    <section>
      <h2>Plan</h2>
      <p className="quiet">{plan.rationale}</p>
      <ol className="plan">
        {plan.sub_questions.map((q) => (
          <li key={q.sub_question_id}>
            {q.text}
            <p className="quiet">
              Looks in {q.needs.map((n) => NEEDS[n]).join(", ")}
              {q.depends_on?.length ? `. Waits for part ${q.depends_on.map((d) => Number(d.slice(3))).join(", ")}` : ""}
            </p>
          </li>
        ))}
      </ol>
    </section>
  );
}

export function Activity({ run, activity }: { run: RunDetail; activity: RunActivity }) {
  const { steps, toolCalls, errors } = activity;
  const roles = [...new Set(run.usage.map((u) => u.role))] as AgentRole[];
  return (
    <div className="activity">
      {errors.filter((e) => e !== rejection(errors)).map((e, i) => (
        <div key={i} className={`note ${e.recovered ? "" : "bad"}`}>
          <AlertTriangle />
          <span><strong>{humanise(e.node)}:</strong> {e.message} {e.recovered ? "The run recovered and carried on." : ""}</span>
        </div>
      ))}
      {run.plan ? <Plan plan={run.plan} /> : null}
      <section>
        <h2>Steps</h2>
        {steps.length ? <ol className="steps">{steps.map((s) => <StepLine key={s.key} step={s} />)}</ol> : <p className="quiet">{run.status === "queued" || run.status === "running" ? "Waiting for the first step." : "No step history is available for this run."}</p>}
      </section>
      {toolCalls.length ? (
        <section>
          <h2>Tool calls</h2>
          <div className="scroll-x" tabIndex={0} role="region" aria-label="Tool calls">
            <table className="grid">
              <thead><tr><th>Tool</th><th>Agent</th><th>Arguments</th><th>Result</th><th className="number">Time</th></tr></thead>
              <tbody>
                {toolCalls.map((c) => (
                  <tr key={c.call_id}>
                    <td>{c.tool}</td>
                    <td>{ROLE_NAMES[c.role]}</td>
                    <td className="arguments"><Arguments values={c.arguments} /></td>
                    <td>{c.ok ? "ok" : <span className="failed">{humanise(c.error_code ?? "failed")}</span>}{(c.attempts ?? 1) > 1 ? `, attempt ${c.attempts}` : ""}</td>
                    <td className="number">{duration(c.latency_ms)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      ) : null}
      {roles.length ? (
        <section>
          <h2>Model use</h2>
          <div className="scroll-x" tabIndex={0} role="region" aria-label="Model use">
            <table className="grid">
              <thead><tr><th>Agent</th><th className="number">Calls</th><th className="number">Images</th><th className="number">Tokens in</th><th className="number">Tokens out</th><th className="number">Time</th></tr></thead>
              <tbody>
                {roles.map((role) => {
                  const calls = run.usage.filter((u) => u.role === role);
                  const sum = (key: "input_tokens" | "output_tokens" | "images" | "latency_ms") => calls.reduce((n, u) => n + (u[key] ?? 0), 0);
                  return (
                    <tr key={role}>
                      <th scope="row">{ROLE_NAMES[role]}</th>
                      <td className="number">{calls.length}</td>
                      <td className="number">{sum("images")}</td>
                      <td className="number">{sum("input_tokens") ? count(sum("input_tokens")) : "not recorded"}</td>
                      <td className="number">{sum("input_tokens") ? count(sum("output_tokens")) : "not recorded"}</td>
                      <td className="number">{duration(sum("latency_ms"))}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          <p className="quiet">
            {plural(run.totals.llm_calls ?? 0, "model call")} and {plural(run.totals.tool_calls ?? 0, "tool call")} in total, cost {usage(run.totals).cost}.
            Model as reported by the provider: {[...new Set(run.usage.map((u) => u.served_model))].join(", ")}.
          </p>
        </section>
      ) : null}
      {run.manifest ? (
        <details>
          <summary>What produced this answer</summary>
          <dl className="manifest">
            {Object.entries(run.manifest).filter(([, v]) => v !== null && typeof v !== "object").map(([k, v]) => (
              <div key={k}><dt>{humanise(k)}</dt><dd>{String(v)}</dd></div>
            ))}
            {Object.entries(run.manifest.prompt_hashes ?? {}).map(([k, v]) => <div key={k}><dt>Prompt {k}</dt><dd>{v}</dd></div>)}
          </dl>
        </details>
      ) : null}
    </div>
  );
}
