# Evaluation

Everything here is run with `uv run python -m mari.evaluation <command>`. It works the same in PowerShell on Windows, on macOS and on Linux. Add `--help` to any command.

The question files `dev.jsonl`, `test.jsonl`, and `annotations.jsonl` are not in this repository. A real run needs those private files.

Campaigns whose name starts with `stand-in-` use invented answers. They check that the evaluation software runs.

## Try it without a key

```
uv run python -m mari.evaluation demo --split dev
```

This invents answers, grades them, and writes a rating page and an evaluation summary. All conditions behave alike in it, except that E6 drops a random claim now and then, so any difference in correctness in that summary is chance.

## Before the real runs

1. The benchmark (`dev.jsonl`, `test.jsonl`, `annotations.jsonl`) is in `data/benchmark/`. Another folder can be passed with `--benchmark`.
2. Ingest the papers, build the search index and the graph, and start the databases and the MCP server (`uv run mari tools`, in its own window).
3. Put the DeepSeek key in `.env` as `MARI_LLM__API_KEY` and `MARI_VLM__API_KEY`.
4. Review the test questions before scoring them.

After any update of the code, stop and start `uv run mari tools` again. The program version stored with each answer describes the experiment program, so a tool server that still runs old code would go unnoticed.

## The order of steps

| Step | Command | Costs money |
|---|---|---|
| 1. Check the tool layer | `check-mcp` | no |
| 2. Check search and graph alone | `check-search`, `check-graph` | no |
| 3. Try all conditions on the 20 development questions | `run --split dev --max-cost 5` | yes |
| 4. Read them, fix prompts and settings, repeat with a new `--campaign` name | | yes |
| 5. Freeze everything, then answer the 100 test questions | `run --split test --max-cost 50` | yes |
| 6. Grade automatically | `judge --campaign test-1` | yes |
| 7. Rate answers | `rating-sheet --campaign test-1`, then `add-ratings FILE --campaign test-1` | no |
| 8. Check the verifier against the ratings | `check-verifier --campaign test-1` | a little |
| 9. Second opinion by Ragas (optional) | `uv run --with ragas==0.4.4 python -m mari.evaluation ragas --campaign test-1` | yes |
| 10. Write the evaluation summary | `report --campaign test-1` | no |

`status` lists all campaigns and what is missing.

The dollar limits in the table are examples. `run` always shows the expected cost and the worst case, and asks before it starts. The first estimate rests on a rough guess of the tokens. After step 3 it rests on the measured development run, so look at it again before step 5: `run --split test --estimate-only`.

**Interruptions.** Every answer is saved as soon as it is finished. After a crash, a restart or Ctrl+C, give the same command again and it continues. A fault that is not the system's own (no credit, network down, a database or the MCP server not running) pauses the run and is not scored.

**Model updates.** DeepSeek changes the model behind `deepseek-flash` without changing the name. The version is read from DeepSeek's pricing page before and during a run and stored with each answer. If the page cannot be read, look it up and pass `--model-version`. Two answers from different versions are never compared. `run --repeat-outdated` answers those questions again and keeps the old answers as `.json.old`.

## Conditions

E0 to E6 each add one part to the one before. E6 is also compared directly with E1, the whole system against plain text RAG. That row answers whether the system as a whole helps, and cannot say which part does. It is the only comparison that may change several parts, and the program refuses any other. S1 has the same model, tools, questions and budget as E6 but a single agent. All conditions answer one question right after each other, in random order, so a slow hour or a model update does not hit only one of them. The system under test gets the question text and nothing else.

**E5 and E6 share one draft for each question.** The draft is written once. E5 is that draft as it stands, and E6 is the same draft after claim checking and revision. So a difference between them comes from the checking and not from the model writing something else the second time. Things to know:

- The draft is saved in `drafts/` before either answer is finished. A run that stops in between continues from it and does not pay for it again.
- Both answers list the calls of the draft, because each of them needed it. Cost, tokens and latency of E6 are therefore those of the whole run. The money spent on a campaign counts each call once.
- If no draft can be written, both have failed. If only the check fails, E6 has failed and E5 stays valid.
- Answering again after a model update redoes the draft and both answers.
- S1 is a run of its own.

## Human rating

The rating page is one HTML file that works offline. It shows the question, the reference answer and every different answer to it, in random order and without the condition. Equal answers appear once. Ratings stay in the browser until they are saved to a file. Clearing the browser data deletes unsaved ratings. Do not open `blind-key.json` before rating is finished.

- **Refusals and failed runs are scored by rule**: a refusal is right for an unanswerable question and wrong for any other.
- **All other answers are read by a person**, also when the reference is a number. A right number can be attached to the wrong model or data set, which a program does not see reliably.
- A question counts in the human scores once all its answers are rated.
- **Rejected claims are rated too.** The claims come from the draft, before E6 removed anything, so the page also holds claims that the verifier rejected. It does not say which.
- **Images**: a claim that rests on a figure or table shows the image itself next to the model's reading of it. Judge by the image. The page holds figures whose licence forbids changed copies, so do not publish or share it.
- **Repeat rating**: `rating-sheet --again` makes a page with 20 of the questions for a second rating. The summary shows how often the two ratings agree.
- **Second rater**: `rating-sheet --second` makes a page with only the questions marked for an independent check. The first imported rating file is the main one. The summary shows how often the other raters agree.
- Blinding is not perfect. An answer that describes a figure in detail can only come from a condition that sees figures.

## What the measures mean

The evaluation summary explains each measure in one line. These need more:

- **Correctness (human)** is the main measure: 1, 0.5 or 0. The judge's correctness stands in for it until people have rated.
- **Retrieval**: gold evidence counts as found when a result comes from the right paper and holds at least half of the quoted text, or is the named figure or table. Passages and images are scored apart, so searching images as well neither helps nor hurts the passage scores. A caption counts as finding the table it belongs to, but holds no values, so **table values** counts only tables whose cells were found. **Gold evidence shown to the writer** covers every route, the graph included, and is the measure to compare conditions with. All these scores depend on the queries that the agents wrote. `check-search` measures search alone.
- **Unsupported claims** and **citation precision** come from the judge. **Location accuracy** does not: it reads the original PDF again and looks for the cited text on the cited page. Tables are compared value by value, because a PDF stores the cells in another order, and a figure's caption may stand on the page next to it. Figures without a caption are left out. In a test on all 136 papers it accepted at least 99.6% of the right pages and at most 0.7% of wrong ones, for text, tables and figures alike.
- **Readings**: a claim that rests on what the vision model read from an image is reported apart from claims that rest on printed text. The judge sees only the reading, so it cannot notice a misread value. The human ratings can.
- **Cut short by the budget** and **no figure could be read** show how many answers were written with less than the condition promises. If there are many, raise the limits in `configs/experiments` for all conditions and start a new campaign.
- **Standard cost** uses off-peak prices without cache discounts. The billed cost depends on the hour and on what ran just before, so it cannot be compared between conditions.
- **Calls cut off by the time limit** of a step report no tokens, so they are missing from the cost. After such timeouts the real bill is a little higher than the summary says. DeepSeek's own usage page has the true total.
- **Latency** is fair only with `--parallel 1`, the default.

## Statistics

Each comparison uses the same questions for both conditions. Intervals are 95% bootstrap intervals over 10,000 resamples of whole questions. The p-value is from a sign-flip test and is corrected for the number of rows in the main table (Holm). In a simulation with 1,500 pairs of equal conditions and 100 questions, the test raised a false alarm in 4.2% of them, and the interval left out zero in 5.1%.

With 100 questions, a difference of a few points will usually not be clear. "No clear difference" does not mean "equal". Results for a single question type rest on 10 to 20 questions and are descriptive. Differences in other measures have intervals but no correction, so treat them as hints.

## How far to trust the automatic grades

The judge is `deepseek-v4-pro`, a different model from the one that answers but from the same company, so the two may share blind spots. The summary compares it with the human ratings and shows Cohen's kappa. If the agreement is poor, do not use the measures marked with `*`. Another judge can be set in `.env` with `MARI_JUDGE_MODEL`, `MARI_JUDGE_BASE_URL` and `MARI_JUDGE_API_KEY`.

E6 removes the claims that its verifier rejects, so the claims left in its answers say nothing about how good the verifier is. The verdicts on the draft do, and they are stored. The summary counts, against the human ratings, the correct claims that it rejected and the wrong claims that it accepted. `check-verifier` runs the same verifier on the rated claims of the conditions that do not verify.

An answer that is the same in E5 and E6 is graded once, so the judge cannot see a difference where there is none.

Ragas is a second opinion. It uses the same judge model, and its usage reporting is switched off.

## The MCP check

It is separate from answer quality. It checks that all promised tools, resources and prompts are offered with the promised schemas, that valid calls work, that wrong calls get the right error, that short faults are survived and permanent ones are reported, and how much time MCP adds. Faults are injected into a second server inside the program, not into the running one.

## Files

`data/experiments/<campaign>/` holds:

| File | Content |
|---|---|
| `campaign.json` | conditions, questions and benchmark checksum, fixed at the start |
| `answers/`, `judgements/`, `verifier/`, `ragas/` | one JSON file for each answer |
| `drafts/` | the draft that E5 and E6 share, one file for each question |
| `ratings/` | rating page, code key and imported ratings |
| `interruptions.jsonl` | faults, with the money they cost |
| `report/report.md` | the evaluation summary |
| `report/*.csv` | estimates, differences, scores for each question, and failures with an empty diagnosis column |
| `report/overview.json` | what the web interface shows; never written for stand-ins, and shown only for test questions |

`data/experiments/checks/` holds the results of `check-mcp`, `check-search` and `check-graph`.

## Known limits

- Real model answers, real cost, and judge agreement with people are not recorded in this repository.
- The checks have not been run here against a filled Qdrant and Neo4j.
- The code avoids known Windows differences in paths, file locks, and text encoding. It has only been run on Linux.
