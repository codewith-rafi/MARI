# Components

| Part | What it provides |
|---|---|
| Contracts | Schemas, API definitions, tool definitions, and experiment files |
| Corpus and ingestion | 136 papers with page-level provenance |
| Retrieval | Dense and BM25 search, fusion, and reranking |
| Graph | Knowledge graph extraction, verification, and multi-hop queries |
| Multimodal | Image search and checked figure and table readings |
| Agents and MCP | End-to-end answering, with recovery from tool and model failures |
| Interface | Answers with citations that open the PDF at the right place |
| Evaluation | Conditions E0 to E6 and S1, plus the MCP checks |

## Checks

| Part | Check |
|---|---|
| Retrieval | Recall@10 on the development questions for dense, hybrid, and reranked search |
| Graph | Precision on a reviewed sample of verified edges |
| Multimodal | Check status for numeric readings, and accuracy on the development figure questions |
| Agents | The run survives a stopped database, a tool timeout, and an invalid model reply, and stays inside its budget |
| MCP | Tools pass schema, success, error, and recovery cases, with latency recorded |
| Interface | A reader can open the quoted passage from any claim |
| Evaluation | Scores can be recomputed from stored outputs, and every score includes its number of questions |

## Experiment rules

1. Tune prompts and settings on the development questions only, then freeze `prompt_set`, the configuration files, and the indexes. After that, run the 100 test questions.
2. Run all conditions close together in time, in an order mixed by question.
3. Store raw outputs first and score them later.
4. Rate correctness without showing the condition. RAGAS is a supporting measure.
5. Compare conditions with a paired bootstrap over questions. Groups of 10 to 20 questions are descriptive only.
6. Keep negative results, including cases where the graph or the multi-agent design does not help.
