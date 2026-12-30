# Architecture

MARI answers questions over a frozen set of medical AI papers. Hybrid retrieval, a knowledge graph, figure and table reading, and claim checking can each be switched on by themselves. Every statement in an answer can be traced to a place in a PDF.

```mermaid
flowchart TB
  UI["React interface"] --> API["FastAPI backend"]
  API --> LG
  subgraph LG["LangGraph: decides what happens next"]
    P[Planner] --> E[Evidence]
    P --> M[Multimodal]
    E --> S[Synthesis]
    M --> S
    S --> V[Verification]
    V -->|unsupported claims| S
    V --> H[Human review]
  end
  LG -->|MCP client| MCP["MCP server: 8 tools, 4 resources, 3 prompts"]
  MCP --> Q[("Qdrant<br/>text and image vectors, BM25")]
  MCP --> N[("Neo4j<br/>verified relationships")]
  MCP --> PG[("PostgreSQL<br/>papers, provenance, runs")]
  ING["Ingestion: MinerU + PyMuPDF"] --> PG
  PG --> Q
  PG --> N
```

## Responsibilities

| Layer | Does | Does not |
|---|---|---|
| FastAPI | requests, access token, event stream, files | reason, or call a model |
| LangGraph | order, parallel branches, retries, checkpoints, the pause for review | reach a database directly |
| MCP server | answer typed tool calls | hold run state, call an LLM, or decide what comes next |
| PostgreSQL | the source of truth for papers, evidence, rejected edges, runs and results | vector or graph search |
| Qdrant, Neo4j | search; both can be rebuilt from PostgreSQL | hold anything that exists nowhere else |

## Agents

| Role | Reads | Writes | Uses a model |
|---|---|---|---|
| Planner | question | `ResearchPlan`: sub-questions and the evidence each needs | LLM |
| Evidence | one sub-question | `EvidenceFindings`: passages, graph paths, candidate figures | LLM and tools |
| Multimodal | candidate figures and tables | `MultimodalFindings`: descriptions and checked readings | VLM and tools |
| Synthesis | all evidence | `DraftReport`: claims, each with evidence ids | LLM |
| Verification | claims and their evidence | `VerificationResult`: one verdict for each claim | three deterministic checks, then the LLM |

Evidence and Multimodal run in parallel, one branch for each sub-question. Assembling the report, enforcing limits and
handling retries are ordinary code.

## From a PDF to a citation

1. **MinerU** finds the text, tables, figures and reading order. **PyMuPDF** opens the same PDF independently.
2. Captions are paired with their figures and tables, and the panels of one figure are joined.
3. Each block records its page and box. PyMuPDF checks that the words are really there (`text_match`).
4. Figures and tables are cropped from the original PDF.
5. Text is cut into chunks. Each chunk keeps a map from its characters to blocks, so a quotation from the middle of a chunk
   still points to its exact page and box.
6. An `EvidenceRecord` copies the quotation. A claim cites the record, and the interface opens the PDF at the box.

## Protection against known failures

| Risk | What prevents it |
|---|---|
| Wrong citation | Evidence ids are content hashes, and reports with unknown ids do not validate |
| The VLM invents values | Readings are stored apart from the source text and compared with it: matched, mismatched or unchecked |
| Wrong graph edges | A closed schema, required evidence, and a check before an edge becomes visible |
| Parsing errors | Comparison with PyMuPDF and the publisher's XML, and page overlays for checking by eye |
| Agent loops | Limits on calls, tokens, rounds and time in `Budget` |
| Instructions hidden in a paper | Evidence is fenced with a random marker, tools only read, and there is no free-form database query |
| Unanswerable questions | Abstaining is a valid result with a reason, and is tested by its own question type |
| A hosted model changes | The served model name, fingerprint and date are stored with every call |
| Invented research gaps | Gaps are a separate claim kind, shown as hypotheses |

## Implementation choices

- **MinerU runs in its own environment.** It requires `openai<3`, while the platform uses version 3. `uvx` handles this.
- **MCP over Streamable HTTP, SDK 2.x.** Version 2 renamed `FastMCP` to `MCPServer` and removed sessions.
- **Phoenix instead of Langfuse.** Phoenix is one container. Self-hosting Langfuse also needs ClickHouse, Redis and blob storage. Usage and cost are recorded in PostgreSQL in any case, so Phoenix is optional. With `MARI_TRACING_URL` set, each finished run is sent there as OpenTelemetry spans, with prompt names, tokens, times and tool arguments, but without the text of prompts. Its login is off in `docker-compose.yml`, because the port is open to this computer only.
- **Docker is optional for the application.** On Windows the databases run in Docker and the application directly, which is
  the simplest way to use the graphics card. The profile `app` runs it in a container as well.
- **Two more relationships,** `STATES_FINDING` and `ABOUT`. With only the original eight, nothing connected to a `Finding`.
- **DeepSeek for both the LLM and the VLM,** with BGE-M3, the reranker and the image model running locally. The provider is a
  setting. A hosted name can move to new weights, so finish all conditions within a short period and check `served_model`.

## Licences

PyMuPDF is AGPL-3.0: a public service built on this code would have to publish its source. 58 of the 136 papers have
non-commercial licences, and 53 of those also forbid derivatives. Their crops are for local use, and `derivatives_allowed`
is false for them. Do not put figures from those papers in a public repository.
