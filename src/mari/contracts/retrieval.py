"""Retrieval requests and results, shared by the retrieval library, the MCP server and the evaluation."""

from __future__ import annotations

from enum import StrEnum

from pydantic import Field

from .base import ChunkId, Contract, ElementId, PaperId
from .documents import Chunk, DocumentElement


class RetrievalMode(StrEnum):
    DENSE = "dense"
    HYBRID = "hybrid"  # dense + BM25, joined by reciprocal rank fusion


class RetrievalFilter(Contract):
    paper_ids: list[PaperId] | None = None
    year_from: int | None = None
    year_to: int | None = None


class RetrievalRequest(Contract):
    query: str = Field(min_length=1, max_length=2000)
    mode: RetrievalMode = RetrievalMode.HYBRID
    rerank: bool = True
    top_k: int = Field(default=10, ge=1, le=50)
    candidates: int = Field(default=50, ge=1, le=200, description="Pool size before fusion and reranking.")
    filter: RetrievalFilter = RetrievalFilter()


class StageScores(Contract):
    """Kept for failure analysis: shows which stage found or lost a passage."""

    dense: float | None = None
    bm25: float | None = None
    fused: float | None = None
    rerank: float | None = None


class RetrievedChunk(Contract):
    rank: int = Field(ge=1)
    chunk: Chunk
    scores: StageScores


class VisualSearchRequest(Contract):
    query: str = Field(min_length=1, max_length=2000)
    kinds: list[str] = ["figure", "table"]
    top_k: int = Field(default=5, ge=1, le=20)
    filter: RetrievalFilter = RetrievalFilter()


class RetrievedVisual(Contract):
    rank: int = Field(ge=1)
    element: DocumentElement
    score: float


class RankedIds(Contract):
    """Compact form used by retrieval metrics."""

    chunk_ids: list[ChunkId] = []
    element_ids: list[ElementId] = []
