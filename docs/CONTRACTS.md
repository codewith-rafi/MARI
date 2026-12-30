# Shared contracts

Every part of the platform talks to the others through the types in `src/mari/contracts`. Generated copies are in
`contracts/`: `openapi.json` for the interface, `mcp.json` for the tools, and `schemas/` for everything else.

## Parts

| Part | Directory | Implements | Reads |
|---|---|---|---|
| Foundation | `contracts`, `db`, `ingestion`, `providers`, `prompts/__init__.py`, `api/app.py` | `Repository`, `create_app`, `OpenAICompatibleModel` | the corpus manifest |
| Retrieval and graph | `retrieval`, `graph` | `TextEmbedder`, `Reranker`, `PassageRetriever`, `GraphExtractor`, `GraphStore` | chunks from `Repository` |
| Multimodal | `multimodal` | `VisualEmbedder`, `VisualRetriever`, `VisualInterpreter` | figure and table elements, their PNG crops |
| Agents and MCP | `agents`, `mcp_server`, `prompts/v1` | the LangGraph graph, the MCP server and client, `RunService` | `mcp.json`, `ResearchState` |
| Interface | `frontend` | the React application | `openapi.json` |
| Evaluation | `evaluation` | runner, metrics, paired bootstrap | `BenchmarkQuestion`, `QuestionResult` |

The interfaces are Python protocols in `src/mari/interfaces.py`. If a contract changes, change it in `contracts` and run `uv run python scripts/export_contracts.py`.

## Rules the types enforce

1. **Identifiers.** `paper_id` is the PMCID. Elements are `PMC1-p003-b012`, `PMC1-fig-2` or `PMC1-tab-1`, and chunks are
   `PMC1-c0007`. All of them are valid Windows file names. Entities are `model:cxr-llava`.
2. **Pages** count from 1 and mean the position in the PDF file. The printed number is `page_label`.
3. **Boxes** are fractions of the page as displayed, with the origin at the top left.
4. **Evidence is copied, never written.** Build it with `EvidenceRecord.from_chunk` or `EvidenceRecord.from_visual`. The
   id is a hash of the content, so the same passage found twice is one record, and an edited quote fails validation.
5. **VLM output is separate from the source.** It goes in `interpretation`, and each value read from an image says whether
   it was matched against printed text.
6. **Every extracted graph edge names its evidence,** and only `verified` edges can appear in a `GraphPath`. Rejected edges
   stay in PostgreSQL so that extraction precision can be measured.
7. **Every sentence shown to a reader is a `Claim`.** A report with a dangling claim or evidence id does not validate.
8. **Each experiment changes one factor.** `load_experiments` refuses a configuration that changes two. The one exception is `whole_system_against` in `e6.yaml`: E6 against E1, the whole system against text RAG.

## How the conditions work

- E0 to E6 run the same LangGraph graph; the factors switch nodes on and off. S1 replaces the five roles with one agent
  that has the same tools and budget, and is compared with E6.
- **What E1 to E4 can see.** Captions and the flat text of tables are in the text index from E1 on, because an ordinary
  PDF-to-text system has them too. E5 adds image search, structured tables and the VLM. This makes the text baseline
  realistic, and a gain in E5 harder to earn.
- `max_evidence_tokens` is the same everywhere, so no condition wins by reading more.
- E0 has no evidence, so its claims have empty `evidence_ids`. Citation metrics do not apply to it.

## Practical notes

- **MCP SDK 2.x**: the server class is `mcp.server.MCPServer` (it was `FastMCP`), and `mcp.Client` accepts a server object
  directly, which makes in-memory tests simple. A `ToolError` reaches the client as `is_error=True` with its message.
  Use `format_tool_error` and `parse_tool_error` so the client can tell a retryable failure from a permanent one.
- **LangGraph 1.3**: `add_node(..., timeout=...)` works on async nodes only. `interrupt()` runs its node again from the
  start on resume, so keep side effects out of the review node. Create the checkpointer with
  `mari.runtime.checkpoint_serializer()`, and start the program with `mari.runtime.run()`, because psycopg's async
  driver does not work on the default Windows event loop.
- **Transport**: use Streamable HTTP between the client and the server. The stdio transport needs the other Windows event
  loop.
- **DeepSeek** has no JSON Schema mode. `structured()` puts the schema in the prompt, validates the reply and allows one
  repair. Thinking is off, because temperature has no effect while it is on.
- **Prompts** live in `prompts/v1/*.md`. Show evidence to a model only through `render_evidence`, which marks paper text as
  untrusted data.
- **Database code is synchronous.** Call it with `asyncio.to_thread` from async code.
