# Passage search and knowledge graph

## Commands

Start the databases with `docker compose up -d` and ingest the papers first. These commands work the same on Windows.

| Command | What it does |
|---|---|
| `uv run python -m mari.retrieval.check` | Checks that BGE-M3 and the reranker load, understand and are fast enough. Needs no database or key. |
| `uv run python -m mari.retrieval.build` | Embeds every passage and switches search to the new index. |
| `uv run python -m mari.graph.build --dry-run` | Shows how much text the graph build would read. Costs nothing. |
| `uv run python -m mari.graph.build --limit 3` | Builds the graph from three papers, to try it cheaply. |
| `uv run python -m mari.graph.build` | Builds the whole graph. |
| `uv run python -m mari.graph.audit sample` | Writes 140 edges to a CSV for a person to check. |
| `uv run python -m mari.graph.audit score data/graph/audit.csv` | Turns the answers into precision with a 95% interval. |

Both builds can be stopped and started again. The index build embeds only missing passages. The graph build saves each
paper in `data/graph/papers`, and pays again only for papers whose text, prompts or model changed, or that failed.
Restart the MCP server after a build, because a running server keeps the version it opened.

### Graphics card on Windows

Run `uv run python scripts/use_gpu.py` once after `uv sync`. Without it, Windows gets a PyTorch that ignores the graphics
card, and embedding and reranking run on the processor. The script adds this to `pyproject.toml` and installs again:

```toml
[[tool.uv.index]]
name = "pytorch-gpu"
url = "https://download.pytorch.org/whl/cu132"
explicit = true

[tool.uv.sources]
torch = [{ index = "pytorch-gpu", marker = "sys_platform == 'win32'" }]
```

The CUDA 13.2 index address follows PyTorch's naming but has not been tried. If it is wrong, take the address that
pytorch.org shows for Windows and pass it with `--index`.

## Passage search

Passages are cut by one of two rules, chosen when the papers are ingested. The default cuts at the paragraph or sentence
end nearest to 300 tokens. The semantic rule embeds every sentence with BGE-M3 and cuts where two neighbours are least
alike (`mari corpus ingest --semantic`). Both cut at sentence ends inside one section, between 120 and 450 tokens.
The rule belongs to the corpus, not to an experiment: E1 to E6 and S1 all read the same passages. Changing it changes
every passage, so build both indexes and the graph again, and record which rule was used. The two rules have
not been compared.

1. The text that is searched is the passage with its paper title and section in front, because a passage often says "our
   model". A table also gets its caption. Dense search, BM25 and the reranker see the same text. Evidence is quoted from the passage alone.
2. Dense: BGE-M3, cosine, compared with every passage. Results do not depend on an approximate index.
3. BM25: k1 = 1.2, b = 0.75, English stemming. "MIMIC-CXR" also matches "MIMIC CXR" and "MIMICCXR".
4. Fusion: reciprocal rank fusion of the two lists, k = 60.
5. Reranking: `bge-reranker-v2-m3` reads the best `candidates` passages after fusion.

`StageScores` keeps the score of every stage. Asking for reranking without a reranker is an error, so E3 can never turn
into E2 unnoticed. `index_version` is a hash of the passages, titles, tokeniser, BM25 settings and embedder name.

## Knowledge graph

Authors and citations come from the corpus manifest. Everything else is extracted, then checked, in this order:

| Step | Who | Reason stored when it fails |
|---|---|---|
| The quotation exists in the passage | code | `quote_not_found` |
| The quotation is not an entry of a reference list | code | `quote_from_reference_list` |
| Every name, dataset and task in the statement is printed in the evidence | code | `name_not_in_evidence` |
| The number is printed there | code | `number_not_in_evidence` |
| Its sign is the printed one, unless the dash could belong to a range such as 0.79-0.83 | code | `number_not_in_evidence` |
| In a table, the number does not stand in the row or column of another name | code | `number_not_in_line_with_names` |
| The evidence supports the statement | language model, which does not see the extraction | `not_supported` |

A fact from a table cites the table with its caption, and the part with the header when a long table was split. The table
check works on parsed cells and on tables stored as lines of text. It was tried on the corpus with rows chosen by a program:
it kept all 908 numbers paired with their own row label, and refused 874 of 908 (96%) paired with the label of another row.
For columns it kept 370 of 374 and refused 322 of 353 (91%). When a merged header has been lost it cannot compare columns
and leaves the decision to the model.

When one name is part of another, the closest match counts. If the table has a row "LLaVA", the row "LLaVA-Med" is not
LLaVA's, and a passage that names only LLaVA-Med is no evidence for LLaVA. On the corpus, 110 of 121 numbers from the row
of such a longer name were refused, and all 129 from the row itself were kept. In at least 5 of the 11 others both rows name
the same thing, because the longer one only has a citation number.

The graph is not built from reference lists, funding notes and similar sections. Search does include the reference lists,
under the section "References", because some questions ask which papers cite another.

The model can reject an edge but cannot rescue one that failed a check in code. Neo4j holds verified edges only.
PostgreSQL keeps all of them, with the reason. What could not become an edge at all is counted in the build summary.

Papers are then joined. Names match when they differ only in case, spaces, hyphens or words such as "dataset", when
`graph/aliases.yaml` lists them as synonyms, or when exactly one entity gives the other name as its alias. Unclear cases
stay apart, because a wrong merge invents a connection between papers. An alias never joins two versions: if one paper
writes LLaMA for LLaMA-2, the two stay separate nodes.

A name in a question is looked up in the same way. A model, dataset or metric that only resembles it, such as GPT-4 for
GPT-4o, scores 0.5 at most, and the agents follow a match from 0.6 on. One slip in a long name is still recognised. So
"BLEU" alone does not find BLEU-4.

### Limits

- The same language model extracts and judges, so its errors can agree. Use the audit for precision, not the acceptance
  rate. The audit does not measure recall: facts that were never extracted are not in it.
- Authors are told apart by name only.
- Citations exist only between papers of the corpus.
- Results on "our internal test set" have no dataset node, so they appear without a dataset.
- The alias list was written from spellings that occur in the corpus, not from the benchmark questions.

## Integration notes

```python
retriever = make_passage_retriever(settings, embedder)  # share one embedder with figure search
await retriever.open()  # sets index_version
store = make_graph_store(settings, repository)
await store.open()  # sets graph_version
app = create_app(..., graph=lambda entity_id, hops: read_neighbourhood(neo4j_driver, entity_id, hops))
```

- `IndexUnavailable`, `GraphUnavailable` and `TimeoutError` are worth retrying (`UNAVAILABLE`, `TIMEOUT`).
  `IndexNotReady` and `GraphNotReady` need a person to run a build. A `ValueError` is an invalid argument.
- Authorship and citation edges carry no evidence record. Cite the paper itself for them.
- `results_for_metric` needs a metric entity. Add paper, dataset, task or model entities to narrow it. Results come
  grouped by dataset, because values from different datasets are not comparable. `models_on_dataset` can be narrowed by
  paper.
- `shared_datasets` takes models or papers.
- `neighbours` shares `limit` between hop lengths and kinds of relationship. Pass `relations` when you know what you want.
- Reranking 50 passages on a CPU can take longer than the 45 second tool timeout. Use a GPU, or lower `candidates` in
  every experiment alike.

## What the agents use

The agents reach search and the graph through the MCP tools only. The MCP resources and prompts serve other clients. No
agent uses them in E0 to E6 or S1, so only the protocol evaluation covers them.

## Citations and reference lists

The graph knows every citation between corpus papers from the manifest, and four of the ten multi-hop test questions use
citations. For a fair comparison, the papers' reference entries are part of the searchable text in every condition, under
the section "References". The graph build does not read those passages: it skips passages that are reference lists, and it
rejects a fact whose quotation is a reference entry inside a mixed passage. The manifest is cleaner than the printed
lists, which still gives the graph a small advantage, so score these four questions separately as well.

## Known limits

- Search quality and speed with the real BGE-M3 and reranker weights are not recorded here. The loading code ran with tiny random models of the same architecture.
- Extraction and checking with DeepSeek are not recorded here. The tests use scripted replies.
- `scripts/use_gpu.py` has not been checked against PyTorch's index, and the retrieval and graph commands have not been run on Windows.

## Tests

`uv run pytest tests/retrieval tests/graph` needs nothing. Add `-m services` to run against the databases. The graph
tests skip themselves when Neo4j holds a real graph.
