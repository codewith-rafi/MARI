"""What each part of the platform offers to the others. Components depend on these, not on each other."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from typing import Protocol, runtime_checkable

from .contracts.agents import HumanReview
from .contracts.api import CreateRunRequest, RunDetail, RunEvent, RunList
from .contracts.documents import Chunk, DocumentElement
from .contracts.evidence import EvidenceRecord, VisualInterpretation
from .contracts.graph import EntityType, GraphEdge, GraphEntity, GraphQuery
from .contracts.mcp_tools import EntityMatch, QueryGraphOutput
from .contracts.retrieval import RetrievalRequest, RetrievedChunk, RetrievedVisual, VisualSearchRequest


@runtime_checkable
class TextEmbedder(Protocol):
    name: str
    dimension: int

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    async def embed_query(self, text: str) -> list[float]: ...


@runtime_checkable
class Reranker(Protocol):
    name: str

    async def score(self, query: str, passages: Sequence[str]) -> list[float]: ...


@runtime_checkable
class VisualEmbedder(Protocol):
    """One image-text model: both methods return vectors in the same space."""

    name: str
    dimension: int

    async def embed_images(self, paths: Sequence[Path]) -> list[list[float]]: ...

    async def embed_query(self, text: str) -> list[float]: ...


class PassageRetriever(Protocol):
    index_version: str

    async def index(self, chunks: Sequence[Chunk]) -> None: ...

    async def search(self, request: RetrievalRequest) -> list[RetrievedChunk]: ...


class VisualRetriever(Protocol):
    index_version: str

    async def index(self, elements: Sequence[DocumentElement]) -> None: ...

    async def search(self, request: VisualSearchRequest) -> list[RetrievedVisual]: ...


class VisualInterpreter(Protocol):
    async def interpret(self, element: DocumentElement, question: str | None = None) -> VisualInterpretation: ...


class GraphStore(Protocol):
    graph_version: str

    async def upsert(self, entities: Sequence[GraphEntity], edges: Sequence[GraphEdge]) -> None: ...

    async def resolve(self, name: str, types: Sequence[EntityType] | None, limit: int) -> list[EntityMatch]: ...

    async def query(self, query: GraphQuery) -> QueryGraphOutput: ...


class GraphExtractor(Protocol):
    """Returns candidates only. Checking them against their evidence is a separate step."""

    async def extract(
        self, paper_id: str, chunks: Sequence[Chunk]
    ) -> tuple[list[GraphEntity], list[GraphEdge], list[EvidenceRecord]]: ...


class ReviewConflict(RuntimeError):
    """The review is about something that is no longer waiting for it. The API answers 409."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class RunService(Protocol):
    """What the HTTP API needs from the agent system."""

    async def create(self, request: CreateRunRequest) -> RunDetail: ...

    async def get(self, run_id: str) -> RunDetail | None: ...

    async def list(self, limit: int, offset: int) -> RunList: ...

    async def review(self, run_id: str, review: HumanReview) -> RunDetail: ...

    async def cancel(self, run_id: str) -> RunDetail: ...

    def events(self, run_id: str, after_seq: int = 0) -> AsyncIterator[RunEvent]: ...
