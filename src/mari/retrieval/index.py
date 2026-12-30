"""Passage search in Qdrant: dense vectors, BM25, reciprocal rank fusion and reranking.

One index build is one collection, ``mari_passages_<version>``, and the version is a hash of everything that affects
results. An alias points to the current one, so a rebuild never leaves a half-filled index in use.
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

import httpx
from qdrant_client import AsyncQdrantClient
from qdrant_client import models as q
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from ..contracts.base import short_hash
from ..contracts.documents import Chunk, ChunkKind
from ..contracts.retrieval import RetrievalFilter, RetrievalMode, RetrievalRequest, RetrievedChunk, StageScores
from ..interfaces import Reranker, TextEmbedder
from .bm25 import TOKENISER_VERSION, BM25Encoder
from .errors import IndexNotReady, IndexUnavailable
from .fusion import reciprocal_rank_fusion

log = logging.getLogger(__name__)

ALIAS = "mari_passages"
_LAYOUT_VERSION = 1
_DENSE, _BM25 = "dense", "bm25"
_NAMESPACE = uuid.UUID("8a3c3a52-5b0e-4a86-8f0e-6f1f5b0c7a11")


@dataclass(frozen=True)
class PaperInfo:
    """What a passage does not say about itself."""

    title: str
    year: int | None = None


def searchable_text(chunk: Chunk, paper: PaperInfo | None, caption: str | None = None) -> str:
    """The passage with its paper title and section in front, and for a table also its caption.

    A passage often says "our model" where the reader needs the name. Dense search, BM25 and the reranker all see this
    text, so no condition gets more context than another. Evidence is always quoted from ``chunk.text`` alone.
    """
    heading = " > ".join([*([paper.title] if paper else []), *chunk.section_path])
    return "\n".join(part for part in (heading, caption, chunk.text) if part)


@asynccontextmanager
async def _qdrant_errors() -> AsyncIterator[None]:
    try:
        yield
    except (ResponseHandlingException, httpx.TransportError) as error:
        raise IndexUnavailable("Qdrant cannot be reached. Is `docker compose up -d` running?") from error
    except UnexpectedResponse as error:
        if error.status_code is not None and error.status_code >= 500:
            raise IndexUnavailable(f"Qdrant failed with HTTP {error.status_code}") from error
        raise


def _point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(_NAMESPACE, chunk_id))


def _query_filter(wanted: RetrievalFilter) -> q.Filter | None:
    must: list[q.Condition] = []
    if wanted.paper_ids is not None:
        must.append(q.FieldCondition(key="paper_id", match=q.MatchAny(any=wanted.paper_ids)))
    if wanted.year_from is not None or wanted.year_to is not None:
        must.append(q.FieldCondition(key="year", range=q.Range(gte=wanted.year_from, lte=wanted.year_to)))
    return q.Filter(must=must) if must else None


class QdrantPassageRetriever:
    def __init__(
        self,
        client: AsyncQdrantClient,
        embedder: TextEmbedder,
        reranker: Reranker | None = None,
        papers: Mapping[str, PaperInfo] | None = None,
        rrf_k: int = 60,
        alias: str = ALIAS,
        batch_size: int = 128,
    ) -> None:
        """``papers`` is needed for building only: the index keeps the text it was built from."""
        self._client = client
        self._embedder = embedder
        self._reranker = reranker
        self._papers = papers or {}
        self._rrf_k = rrf_k
        self._alias = alias
        self._batch_size = batch_size
        self._collection: str | None = None

    @property
    def index_version(self) -> str:
        return self._collection.removeprefix(f"{self._alias}_") if self._collection else "not-loaded"

    async def open(self) -> str:
        """Fix the current index for the life of this object and return its version."""
        async with _qdrant_errors():
            aliases = (await self._client.get_aliases()).aliases
            collection = next((a.collection_name for a in aliases if a.alias_name == self._alias), None)
            if collection is None:
                raise IndexNotReady("There is no passage index. Build it with: uv run mari index passages")
            info = await self._client.get_collection(collection)
        vectors = info.config.params.vectors
        built_with = (info.config.metadata or {}).get("embedder")
        if not isinstance(vectors, dict) or built_with != self._embedder.name:
            raise IndexNotReady(f"The index was built with {built_with}, not {self._embedder.name}. Build it again.")
        self._collection = collection
        return self.index_version

    # --- Building ---

    async def index(self, chunks: Sequence[Chunk]) -> None:
        """Build the index for exactly these chunks and make it current. An interrupted build continues."""
        if not chunks:
            raise ValueError("there are no chunks to index")
        chunks = sorted(chunks, key=lambda c: c.chunk_id)
        if len({c.chunk_id for c in chunks}) != len(chunks):
            raise ValueError("duplicate chunk ids")
        captions = {c.spans[0].element_id: c.text for c in chunks if c.kind is ChunkKind.CAPTION}
        texts = [
            searchable_text(
                c,
                self._papers.get(c.paper_id),
                captions.get(c.spans[0].element_id) if c.kind is ChunkKind.TABLE_TEXT else None,
            )
            for c in chunks
        ]
        years = [paper.year if (paper := self._papers.get(c.paper_id)) else None for c in chunks]
        encoder = BM25Encoder.fit(texts)
        content = [[c.model_dump(mode="json"), t, y] for c, t, y in zip(chunks, texts, years, strict=True)]
        recipe = [_LAYOUT_VERSION, TOKENISER_VERSION, encoder.k1, encoder.b, self._embedder.name]
        version = f"ix-{short_hash(recipe, content)}"
        collection = f"{self._alias}_{version}"

        async with _qdrant_errors():
            if not await self._client.collection_exists(collection):
                await self._create(collection, len(chunks))
            stored = await self._stored_ids(collection)
            missing = [i for i, c in enumerate(chunks) if _point_id(c.chunk_id) not in stored]
            for start in range(0, len(missing), self._batch_size):
                batch = missing[start : start + self._batch_size]
                vectors = await self._embedder.embed_documents([texts[i] for i in batch])
                await self._client.upsert(
                    collection,
                    [
                        self._point(chunks[i], texts[i], years[i], vector, encoder)
                        for i, vector in zip(batch, vectors, strict=True)
                    ],
                    wait=True,
                )
                log.info("indexed %d of %d passages", len(chunks) - len(missing) + start + len(batch), len(chunks))
            count = (await self._client.count(collection, exact=True)).count
            if count != len(chunks):
                raise RuntimeError(f"{collection} holds {count} passages instead of {len(chunks)}")
            await self._point_alias_to(collection)
        self._collection = collection

    async def _create(self, collection: str, n_chunks: int) -> None:
        await self._client.create_collection(
            collection,
            vectors_config={_DENSE: q.VectorParams(size=self._embedder.dimension, distance=q.Distance.COSINE)},
            sparse_vectors_config={_BM25: q.SparseVectorParams(modifier=q.Modifier.IDF)},
            metadata={"embedder": self._embedder.name, "chunks": n_chunks},
        )
        await self._client.create_payload_index(collection, "paper_id", q.PayloadSchemaType.KEYWORD)
        await self._client.create_payload_index(collection, "year", q.PayloadSchemaType.INTEGER)

    async def _stored_ids(self, collection: str) -> set[str]:
        ids: set[str] = set()
        offset: Any = None
        while True:
            points, offset = await self._client.scroll(
                collection, limit=1000, offset=offset, with_payload=False, with_vectors=False
            )
            ids.update(str(point.id) for point in points)
            if offset is None:
                return ids

    @staticmethod
    def _point(chunk: Chunk, text: str, year: int | None, vector: list[float], encoder: BM25Encoder) -> q.PointStruct:
        terms = encoder.document(text)
        return q.PointStruct(
            id=_point_id(chunk.chunk_id),
            vector={_DENSE: vector, _BM25: q.SparseVector(indices=terms.indices, values=terms.values)},
            payload={"paper_id": chunk.paper_id, "year": year, "text": text, "chunk": chunk.model_dump(mode="json")},
        )

    async def _point_alias_to(self, collection: str) -> None:
        aliases = (await self._client.get_aliases()).aliases
        operations: list[Any] = [
            q.DeleteAliasOperation(delete_alias=q.DeleteAlias(alias_name=self._alias))
            for a in aliases
            if a.alias_name == self._alias
        ]
        operations.append(
            q.CreateAliasOperation(create_alias=q.CreateAlias(collection_name=collection, alias_name=self._alias))
        )
        await self._client.update_collection_aliases(change_aliases_operations=operations)

    async def drop_old_versions(self) -> list[str]:
        """Delete every build of this index except the one in use."""
        current = self._collection or f"{self._alias}_{await self.open()}"
        async with _qdrant_errors():
            names = [c.name for c in (await self._client.get_collections()).collections]
            old = [n for n in names if n.startswith(f"{self._alias}_ix-") and n != current]
            for name in old:
                await self._client.delete_collection(name)
        return old

    # --- Searching ---

    async def search(self, request: RetrievalRequest) -> list[RetrievedChunk]:
        if request.rerank and self._reranker is None:
            # Falling back silently would turn one experimental condition into another.
            raise ValueError("this retriever has no reranker; send rerank=false")
        if self._collection is None:
            await self.open()
        assert self._collection is not None
        pool = max(request.top_k, request.candidates)
        shared = {
            "filter": _query_filter(request.filter),
            "limit": pool,
            "with_payload": True,
            # The corpus is small enough to compare with every passage, so results do not depend on graph construction.
            "params": q.SearchParams(exact=True),
        }
        queries = [q.QueryRequest(query=await self._embedder.embed_query(request.query), using=_DENSE, **shared)]
        terms = BM25Encoder.query(request.query)
        if request.mode is RetrievalMode.HYBRID and terms.indices:
            sparse = q.SparseVector(indices=terms.indices, values=terms.values)
            queries.append(q.QueryRequest(query=sparse, using=_BM25, **shared))
        async with _qdrant_errors():
            responses = await self._client.query_batch_points(self._collection, requests=queries)

        payloads: dict[str, dict[str, Any]] = {}
        stages: list[dict[str, float]] = []
        for response in responses:
            hits = {point.payload["chunk"]["chunk_id"]: point for point in response.points if point.payload}
            payloads |= {chunk_id: point.payload for chunk_id, point in hits.items() if point.payload}
            ranked = sorted(hits, key=lambda chunk_id: (-hits[chunk_id].score, chunk_id))
            stages.append({chunk_id: hits[chunk_id].score for chunk_id in ranked})
        dense, bm25 = stages[0], stages[1] if len(stages) > 1 else {}

        fused: dict[str, float] = {}
        order = list(dense)
        if request.mode is RetrievalMode.HYBRID:
            fused = dict(reciprocal_rank_fusion([list(dense), list(bm25)], self._rrf_k))
            order = list(fused)
        order = order[:pool]

        reranked: dict[str, float] = {}
        if request.rerank and self._reranker is not None:
            scores = await self._reranker.score(request.query, [payloads[c]["text"] for c in order])
            reranked = dict(zip(order, scores, strict=True))
            order = sorted(order, key=lambda c: -reranked[c])  # stable: ties keep the earlier order

        return [
            RetrievedChunk(
                rank=rank,
                chunk=Chunk.model_validate(payloads[chunk_id]["chunk"]),
                scores=StageScores(
                    dense=dense.get(chunk_id),
                    bm25=bm25.get(chunk_id),
                    fused=fused.get(chunk_id),
                    rerank=reranked.get(chunk_id),
                ),
            )
            for rank, chunk_id in enumerate(order[: request.top_k], start=1)
        ]
