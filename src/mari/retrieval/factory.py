from __future__ import annotations

from qdrant_client import AsyncQdrantClient

from ..config import Settings
from ..db.repository import Repository
from .index import PaperInfo, QdrantPassageRetriever
from .models import BgeM3Embedder, BgeReranker


def make_text_embedder(settings: Settings) -> BgeM3Embedder:
    return BgeM3Embedder(settings.text_embedding_model, settings.model_device)


def make_passage_retriever(
    settings: Settings, embedder: BgeM3Embedder | None = None, rrf_k: int = 60, reranker: BgeReranker | None = None
) -> QdrantPassageRetriever:
    """The retriever used by the MCP server. Pass ``embedder`` to share one loaded model with other code."""
    return QdrantPassageRetriever(
        AsyncQdrantClient(url=settings.qdrant_url, timeout=60),
        embedder or make_text_embedder(settings),
        reranker or BgeReranker(settings.reranker_model, settings.model_device),
        rrf_k=rrf_k,
    )


def paper_info(repository: Repository) -> dict[str, PaperInfo]:
    papers = (repository.paper(paper_id) for paper_id in repository.paper_ids())
    return {paper.paper_id: PaperInfo(paper.title, paper.year) for paper in papers if paper}
