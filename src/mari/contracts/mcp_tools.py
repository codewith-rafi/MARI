"""The MCP surface: names, inputs, outputs and errors of every tool, resource and prompt.

LangGraph decides *when* a tool is called. The server only answers; it holds no run state and calls no LLM.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum

from pydantic import Field

from .base import ChunkId, Contract, ElementId, EntityId, EvidenceId, PaperId
from .documents import Chunk, DocumentElement
from .evidence import EvidenceRecord
from .graph import EntityType, GraphEntity, GraphPath, GraphQuery
from .retrieval import RetrievalRequest, RetrievedChunk, RetrievedVisual, VisualSearchRequest

SERVER_NAME = "mari-research"


class PaperSummary(Contract):
    paper_id: PaperId
    title: str
    authors: list[str] = []
    year: int | None = None
    journal: str | None = None
    doi: str | None = None
    license: str
    pages: int
    figures: int
    tables: int


class SearchPapersInput(Contract):
    query: str = Field(
        default="", max_length=500, description="Words from the title, authors or topic. Empty lists all."
    )
    year_from: int | None = None
    year_to: int | None = None
    limit: int = Field(default=20, ge=1, le=200)
    offset: int = Field(default=0, ge=0)


class SearchPapersOutput(Contract):
    papers: list[PaperSummary]
    total: int


class SearchPassagesOutput(Contract):
    results: list[RetrievedChunk]
    index_version: str


class GetPassageInput(Contract):
    chunk_id: ChunkId
    neighbours: int = Field(default=0, ge=0, le=3, description="How many chunks to add on each side.")


class GetPassageOutput(Contract):
    chunks: list[Chunk]


class ResolveEntityInput(Contract):
    name: str = Field(min_length=1, max_length=200)
    types: list[EntityType] | None = None
    limit: int = Field(default=5, ge=1, le=20)


class EntityMatch(Contract):
    entity: GraphEntity
    score: float


class ResolveEntityOutput(Contract):
    matches: list[EntityMatch]


class QueryGraphOutput(Contract):
    paths: list[GraphPath]
    evidence: list[EvidenceRecord] = Field(description="Every record cited by an edge in ``paths``.")
    graph_version: str


class SearchVisualsOutput(Contract):
    results: list[RetrievedVisual]
    index_version: str


class GetVisualInput(Contract):
    element_id: ElementId


class GetVisualOutput(Contract):
    element: DocumentElement
    image_uri: str = Field(description="MCP resource that returns the PNG crop.")


class CheckQuoteInput(Contract):
    paper_id: PaperId
    quote: str = Field(min_length=1, max_length=4000)
    element_id: ElementId | None = None


class CheckQuoteOutput(Contract):
    found: bool
    element_ids: list[ElementId] = []


class ToolErrorCode(StrEnum):
    NOT_FOUND = "NOT_FOUND"
    INVALID_ARGUMENT = "INVALID_ARGUMENT"
    UNAVAILABLE = "UNAVAILABLE"
    TIMEOUT = "TIMEOUT"
    INTERNAL = "INTERNAL"

    @property
    def retryable(self) -> bool:
        return self in (ToolErrorCode.UNAVAILABLE, ToolErrorCode.TIMEOUT)


def format_tool_error(code: ToolErrorCode, message: str) -> str:
    """Text for ``mcp.server.mcpserver.exceptions.ToolError``. The client parses the code back out."""
    return f"[{code.value}] {message}"


def parse_tool_error(text: str) -> ToolErrorCode:
    for code in ToolErrorCode:
        if f"[{code.value}]" in text:
            return code
    return ToolErrorCode.INVALID_ARGUMENT if "validation error" in text else ToolErrorCode.INTERNAL


@dataclass(frozen=True)
class ToolContract:
    input: type[Contract]
    output: type[Contract]
    description: str


#: The fields of ``input`` are the tool's own arguments (flat), so the advertised JSON Schema stays simple.
TOOLS: Mapping[str, ToolContract] = {
    "search_papers": ToolContract(
        SearchPapersInput, SearchPapersOutput, "List papers in the corpus by title, author or topic."
    ),
    "search_passages": ToolContract(
        RetrievalRequest, SearchPassagesOutput, "Find passages that answer a query, with their exact page locations."
    ),
    "get_passage": ToolContract(
        GetPassageInput, GetPassageOutput, "Read one passage again, optionally with the text around it."
    ),
    "resolve_entity": ToolContract(
        ResolveEntityInput, ResolveEntityOutput, "Turn a name such as 'MIMIC-CXR' into knowledge-graph entity ids."
    ),
    "query_graph": ToolContract(
        GraphQuery,
        QueryGraphOutput,
        "Follow verified relationships between papers, models, datasets, tasks and metrics.",
    ),
    "search_visuals": ToolContract(
        VisualSearchRequest, SearchVisualsOutput, "Find figures and tables whose image or caption matches a query."
    ),
    "get_visual": ToolContract(
        GetVisualInput, GetVisualOutput, "Get one figure or table: caption, table cells and a link to its image."
    ),
    "check_quote": ToolContract(
        CheckQuoteInput, CheckQuoteOutput, "Check that a quotation really occurs in a paper, without using a model."
    ),
}

RESOURCES: Mapping[str, str] = {
    "paper://{paper_id}": "Paper metadata as JSON (PaperSummary).",
    "paper://{paper_id}/page/{page}": "Text of one PDF page in reading order. Page numbers start at 1.",
    "visual://{element_id}": "PNG crop of a figure or table.",
    "graph://schema": "Entity types, relationship types and allowed endpoints, as JSON.",
}

PROMPTS: Mapping[str, str] = {
    "compare_papers": "Compare papers on chosen aspects, with evidence for each cell. Arguments: paper_ids, aspects.",
    "explain_visual": "Explain one figure or table using only what is visible. Arguments: element_id, question.",
    "find_research_gaps": "Propose candidate research gaps as hypotheses, each with evidence. Arguments: topic.",
}


class McpEvaluationCase(Contract):
    """One scripted call for the separate MCP evaluation."""

    case_id: str
    tool: str
    arguments: dict[str, object]
    expect_error: ToolErrorCode | None = None
    inject_fault: ToolErrorCode | None = None
    cites: list[EvidenceId] = []
    entities: list[EntityId] = []
