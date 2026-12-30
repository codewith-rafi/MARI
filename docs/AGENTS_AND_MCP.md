# Agents and MCP

LangGraph decides which agent works next. MCP only gives the agents their tools. No other part starts work.

```mermaid
flowchart LR
  start([question]) --> planner --> coordinate
  coordinate -->|"parallel, one per sub-question"| evidence --> coordinate
  coordinate -->|"parallel, if figures or tables matter"| multimodal --> coordinate
  coordinate --> synthesis --> verification
  verification -->|rejected claims only| synthesis
  verification --> assemble --> review{{human review}}
  review -->|revise| synthesis
  review --> done([report])
```

E0 starts at `synthesis`. `verification` exists only in E6 and S1. S1 replaces the planner, evidence and multimodal
agents with one node, `agent`, that repeats until it decides to finish.

## The roles

| Role | Uses the model for | Leaves to ordinary code |
|---|---|---|
| Planner | splitting the question, naming what evidence is needed | checking paper ids, removing circular dependencies |
| Evidence | choosing passages, deciding whether they are enough, wording the next search | search settings, rank fusion, choice of graph query |
| Multimodal | reading a figure or table (`mari.multimodal`) | choosing at most two visuals for each sub-question |
| Synthesis | writing and rewriting claims | turning handles into evidence ids, building the table |
| Verification | judging whether the cited text says what the claim says | citation, quotation and number checks |

The model sees short handles (E1, E2). Code turns them into evidence ids, so a model never writes an id, a page number or
a quotation. A claim that cites nothing real is dropped in every condition that has retrieval.

## Decisions that matter for the experiments

- **Search settings come from the experiment file.** No agent can change the mode, reranking or depth.
- **The planner's choice of papers is a hint.** The sub-question itself is always searched in all papers.
- **Part of every budget is held back** for writing and checking: 6 model calls, 14 tool calls and 60,000 tokens, or a
  third of the limit if that is less. This also applies where nothing is verified, so E5 and E6 gather the same evidence.
- **S1 gets the same** tools, search settings, evidence budget, limits, writing prompt and checks. It checks its own
  claims. The difference is the organisation: one role takes one action at a time. Within the same limits it may search
  more often than the five roles do, so record the searches and tokens of both.
- **E5 and E6 share one draft.** `QuestionRunner.draft(question, configs, run_id)` stops before the claims are checked.
  `finish(shared, config, run_id)` continues from that draft, also in a new process that has only the stored
  `SharedDraft`. E5 is the draft as it is, E6 is the same draft after checking. Both count the cost of the draft.
- **The graph is asked only when the planner wants relationships** (`graph` in `needs`). It adds evidence but does not
  change the ranking below.
- **`RankedIds.chunk_ids`** joins the ranking of every `search_passages` call by reciprocal rank fusion, in the same way
  for the five roles and S1. `element_ids` does this for `search_visuals`. Nothing a model selected is in them.
- **`first_draft`, `first_verification`, `verification`** keep the draft as it was written, its first verdicts, and the
  last verdict of every claim, also of claims that were left out. `evidence_shown` is what the writer saw.
- **The evidence budget** is counted as characters divided by 3.5. Real token use comes from the provider.

## How a claim is checked

1. It cites at least one record, and every cited record exists.
2. The quotation is printed in the paper (`check_quote`).
3. Every number in the claim is in the cited evidence, with its sign, size (30k is not 300k) and unit. 81% and 0.81 are
   equal, 0.8 and 0.81 are not, and 81% is not 81 patients. A value that was only read from an image passes with a note,
   unless it was read for something else. The claim is then marked `unconfirmed_reading`.
   Where a rule cannot decide, the check passes with a note and the model judge decides: 72.7% for a printed 72.7, "three
   datasets" for a list of three names, 85% for 85.05%, a difference of two values in the claim.
4. The model judges whether the evidence supports the claim.

Code can lower the model's verdict but never raise it. A number that is not in the evidence makes a claim unsupported. If
the judgement could not be made, the claim is `partial`, never `supported`. Rejected claims get one rewrite. What is still
unsupported or contradicted is left out, and the report is then `partial`, or `abstained` when nothing is left.
`report.left_out` counts these claims. `confidence` is only about the claims that are shown.

A check that could not be done has `passed = None`, and the claim is at most `partial`. Verdicts whose numbers do not
belong to the batch are not used: the batch is asked again once.

Headings, table titles, row names, cells and the reason for a missing answer are not claims, so nobody checks them. Code
replaces or drops them when they say something that the claims, the question or the sources do not (`labels.py`).

## When something fails

| Problem | What happens |
|---|---|
| A tool answers `UNAVAILABLE` or `TIMEOUT` | up to `tool_retries` more attempts, with growing pauses |
| The planner fails | the question itself becomes the only sub-question |
| The choice of passages fails | the five best ranked passages are kept |
| One branch is too slow | the others continue without it |
| The graph or figure search is down | the run continues with text, and records it in `errors` |
| Text search fails for all or a part | the run fails when nothing else was found. It does not claim that the papers lack an answer |
| The question has more parts than allowed | the other parts are named in the answer, which is then `partial` |
| The single agent's reply is unusable | one more attempt, then the best passages so far are kept |
| One figure cannot be read | `vision_failed` in `errors` and a note in the report |
| In an experiment, a needed part never answers | the experiment stops: `tools_unavailable`, or `vision_unavailable` for the vision model. `.usage` has the cost |
| One figure is refused, or a tool crashes on one question | the answer is written without it and says so. The same part failing in four runs in a row stops the experiment |
| A second review, or one of an old draft | refused with 409 |
| No key, no credit | the run stops at the first call and says so |
| The program stops | `recover()` continues from the last checkpoint in PostgreSQL |

With SQLite, checkpoints are kept in memory only, so unfinished runs are closed as failed after a restart.

## What the agents use of MCP

The agents call the MCP tools. The server also offers resources and prompts for other MCP clients. The agents do not use
them; `check-mcp` tests them.

## Wiring

```python
# MCP server, its own process. Start it with mari.runtime.run().
server = create_server(Backends(repository, PaperFiles(settings.papers_dir), passages, visuals, graph))
await serve(server, settings.mcp_url)

# API process
async with open_run_service(settings, repository, llm, visual_reader) as runs:
    app = create_app(settings, repository, runs=runs)
    ...

# Experiments
runner = QuestionRunner(system, manifest_builder(settings, repository))
run, retrieved = await runner.answer(question, config, run_id)
shared = await runner.draft(question, [e5, e6], draft_id)  # DraftFailed if there is no draft
run, retrieved = await runner.finish(shared, e6, run_id)
```

- A part of `Backends` that is None makes only its own tools answer `UNAVAILABLE`.
- `visual_reader` needs `read(element, question)` that returns `interpretation`, `answerable` and `usage`.
  `VlmInterpreter` has it. A figure that does not answer the question is not used as evidence.
- `create_server(..., before_call=...)` runs before each tool call. The MCP evaluation injects faults there.
- The manifest records the chunking from `options["chunking"]` of the stored parser information. Ingestion writes it.
- The server has no login. It listens on 127.0.0.1 only. Do not open it to a network.

## Tests

`uv run pytest tests/unit` needs no key and no database. `uv run pytest -m services tests/services` needs PostgreSQL, and
uses `MARI_TEST_DATABASE_URL` if it is set. The model is a stand-in in all of them: they show that the workflow behaves,
not how good DeepSeek's plans, answers and verdicts are.
