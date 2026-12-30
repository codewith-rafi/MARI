import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Link, useNavigate } from "react-router";
import { api } from "../api/client";
import { PaperPicker } from "../components/PaperPicker";
import { ErrorNote, Page } from "../components/ui";
import { plural } from "../lib/format";
import { SAMPLE } from "../lib/mode";
import { RunTable } from "./RunsPage";

const EXAMPLES = [
  "Compare recent vision-language models for chest X-ray understanding. What are their architectures, training datasets, metrics, results and limitations?",
  "Which datasets are used to evaluate radiology report generation, and which papers use the same ones?",
  "What do the papers' figures show about how image and text encoders are joined?",
];
const MIN = 5;
const MAX = 2000;

export function AskPage() {
  const navigate = useNavigate();
  const client = useQueryClient();
  const [question, setQuestion] = useState("");
  const [experiment, setExperiment] = useState("E6");
  const [review, setReview] = useState(false);
  const [papers, setPapers] = useState<string[]>([]);
  const [picking, setPicking] = useState(false);
  const experiments = useQuery({ queryKey: ["experiments"], queryFn: ({ signal }) => api.experiments(signal) });
  const recent = useQuery({ queryKey: ["runs", 5, 0], queryFn: ({ signal }) => api.runs(5, 0, signal) });
  const create = useMutation({
    mutationFn: () => api.createRun({ question: question.trim(), experiment_id: experiment, require_review: review, paper_ids: papers.length ? papers : null }),
    onSuccess: (run) => {
      client.setQueryData(["run", run.run_id], run);
      void client.invalidateQueries({ queryKey: ["runs"] });
      void navigate(`/runs/${encodeURIComponent(run.run_id)}`);
    },
  });
  const ready = question.trim().length >= MIN && question.trim().length <= MAX && !create.isPending;
  const chosen = experiments.data?.experiments.find((e) => e.experiment_id === experiment);

  return (
    <Page title="Ask">
      <form className="ask" onSubmit={(e) => (e.preventDefault(), ready && create.mutate())}>
        <h1><label htmlFor="question">What do you want to know from the papers?</label></h1>
        {SAMPLE ? <p className="note"><span>Sample mode replays one recorded run. It does not read your question.</span></p> : null}
        <textarea
          id="question" rows={4} value={question} maxLength={MAX} onChange={(e) => setQuestion(e.target.value)}
          onKeyDown={(e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) e.currentTarget.form?.requestSubmit(); }}
        />
        <div className="ask-options">
          <label>
            Configuration
            <select value={experiment} onChange={(e) => setExperiment(e.target.value)}>
              {experiments.data?.experiments.map((e) => <option key={e.experiment_id} value={e.experiment_id}>{e.experiment_id}: {e.name}{e.experiment_id === "E6" ? " (full system)" : ""}</option>) ?? <option value="E6">E6 (full system)</option>}
            </select>
          </label>
          <button type="button" onClick={() => setPicking(true)}>{papers.length ? `Only ${plural(papers.length, "paper")}` : "All papers"}</button>
        </div>
        <div className="tools">
          <label className="check"><input type="checkbox" checked={review} onChange={(e) => setReview(e.target.checked)} /> Let me review the answer before it is final</label>
          <span className="spring" />
          <button className="primary" disabled={!ready}>{create.isPending ? "Starting…" : "Ask"}</button>
        </div>
        {chosen && experiment !== "E6" ? <p className="quiet">{chosen.tests}</p> : null}
        {create.error ? <ErrorNote error={create.error} /> : null}
      </form>
      {picking ? <PaperPicker selected={papers} onClose={() => setPicking(false)} onChange={setPapers} /> : null}
      <section>
        <h2>Questions to start from</h2>
        <ul className="examples">{EXAMPLES.map((e) => <li key={e}><button className="text" onClick={() => (setQuestion(e), document.getElementById("question")?.focus())}>{e}</button></li>)}</ul>
      </section>
      <section>
        <h2>Recent answers</h2>
        {recent.error ? <ErrorNote error={recent.error} retry={() => void recent.refetch()} /> : null}
        {recent.data ? <RunTable runs={recent.data.runs} /> : null}
        {recent.data && recent.data.total > 5 ? <p><Link to="/runs">All {recent.data.total} answers</Link></p> : null}
      </section>
    </Page>
  );
}
