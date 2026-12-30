"""Search over figures and tables: the image itself (SigLIP) joined with the printed caption and table text (BM25).

The two rankings are joined by weighted reciprocal rank fusion. The weights are not the usual equal ones. On this
corpus an equally weighted image ranking made results worse than captions alone; see docs/MULTIMODAL.md.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import uuid
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client import models as q

from ..config import Settings
from ..contracts.base import short_hash
from ..contracts.documents import VISUAL_KINDS, DocumentElement
from ..contracts.retrieval import RetrievalFilter, RetrievedVisual, VisualSearchRequest
from ..db.repository import Repository
from ..interfaces import VisualEmbedder
from ..storage import PaperFiles
from .lexical import document_vector, query_vector, words

logger = logging.getLogger(__name__)

ALIAS = "mari_visuals"
RRF_K = 10
IMAGE_WEIGHT = 0.5
CAPTION_WEIGHT = 1.0
_POOL = 100
_BATCH = 64
_INDEX_FORMAT = 1

PapersInYears = Callable[[int | None, int | None], Sequence[str]]


class VisualIndexMissing(ConnectionError):
    """Nothing has been indexed yet. To a caller this is the same as a database that is down, not an empty result."""


class QdrantVisualRetriever:
    """Implements ``VisualRetriever``.

    ``index`` takes the figures and tables of the whole corpus and replaces the previous index. The new collection is
    filled first and the alias moves at the end, so searches never see a half-built index.
    """

    def __init__(
        self,
        client: QdrantClient,
        embedder: VisualEmbedder,
        files: PaperFiles,
        papers_in_years: PapersInYears | None = None,
        *,
        image_weight: float = IMAGE_WEIGHT,
        caption_weight: float = CAPTION_WEIGHT,
    ) -> None:
        if image_weight <= 0 and caption_weight <= 0:
            raise ValueError("at least one of the two rankings needs a weight above zero")
        self._client = client
        self._embedder = embedder
        self._files = files
        self._papers_in_years = papers_in_years
        self._weights = {"image": image_weight, "caption": caption_weight}

    @classmethod
    def from_settings(
        cls, settings: Settings, repository: Repository, embedder: VisualEmbedder
    ) -> QdrantVisualRetriever:
        def papers_in_years(first: int | None, last: int | None) -> list[str]:
            papers, _ = repository.paper_summaries(year_from=first, year_to=last, limit=1_000_000)
            return [paper.paper_id for paper in papers]

        client = QdrantClient(url=settings.qdrant_url, timeout=60)
        return cls(client, embedder, PaperFiles(settings.papers_dir), papers_in_years)

    @property
    def index_version(self) -> str:
        """Names the model, the settings and the exact content of the index in use."""
        collection = self._current()
        weights = "-".join(f"{name}{weight:g}" for name, weight in self._weights.items())
        return f"{collection.removeprefix(ALIAS + '_')}-rrf{RRF_K}-{weights}"

    # --- Building ---

    async def index(self, elements: Sequence[DocumentElement]) -> None:
        visuals = [element for element in elements if element.kind in VISUAL_KINDS]
        if len({element.element_id for element in visuals}) != len(visuals):
            raise ValueError("the same figure or table was passed twice")
        images = await asyncio.to_thread(self._images, visuals)
        content = sorted((e.element_id, short_hash(_payload(e)), _sha(images, e)) for e in visuals)
        collection = f"{ALIAS}_{short_hash(_INDEX_FORMAT, self._embedder.name, content)}"
        if await asyncio.to_thread(self._is_complete, collection, len(visuals)):
            await asyncio.to_thread(self._activate, collection)
            return
        known = await asyncio.to_thread(self._known_vectors, collection)
        await asyncio.to_thread(self._create, collection)

        documents = {element.element_id: words(_text(element)) for element in visuals}
        average = sum(map(len, documents.values())) / max(len(documents), 1)
        for start in range(0, len(visuals), _BATCH):
            batch = visuals[start : start + _BATCH]
            wanted = {images[e.element_id] for e in batch if e.element_id in images}
            new = [(sha, path) for sha, path in {sha: path for sha, path in wanted}.items() if sha not in known]
            vectors = await self._embedder.embed_images([path for _, path in new]) if new else []
            known.update(zip((sha for sha, _ in new), vectors, strict=True))
            points = [self._point(e, documents[e.element_id], average, images, known) for e in batch]
            await asyncio.to_thread(self._client.upsert, collection, points, wait=True)
            logger.info("%d of %d figures and tables", start + len(batch), len(visuals))
        await asyncio.to_thread(self._activate, collection)

    def _images(self, elements: Sequence[DocumentElement]) -> dict[str, tuple[str, Path]]:
        found = {}
        for element in elements:
            path = self._files.image(element)
            if path is not None and path.is_file():
                found[element.element_id] = (hashlib.sha256(path.read_bytes()).hexdigest(), path)
        return found

    def _create(self, collection: str) -> None:
        if self._client.collection_exists(collection):  # left over from a build that was interrupted
            self._client.delete_collection(collection)
        self._client.create_collection(
            collection,
            vectors_config={"image": q.VectorParams(size=self._embedder.dimension, distance=q.Distance.COSINE)},
            sparse_vectors_config={"caption": q.SparseVectorParams(modifier=q.Modifier.IDF)},
            metadata={"model": self._embedder.name},
        )
        for field in ("paper_id", "kind"):
            self._client.create_payload_index(collection, field, q.PayloadSchemaType.KEYWORD)

    @staticmethod
    def _point(
        element: DocumentElement,
        tokens: list[str],
        average: float,
        images: dict[str, tuple[str, Path]],
        vectors: dict[str, list[float]],
    ) -> q.PointStruct:
        named: dict[str, Any] = {}
        sha = _sha(images, element)
        if sha:
            named["image"] = vectors[sha]
        if tokens:
            indices, values = document_vector(tokens, average)
            named["caption"] = q.SparseVector(indices=indices, values=values)
        return q.PointStruct(
            id=str(uuid.uuid5(uuid.NAMESPACE_URL, element.element_id)),
            vector=named,
            payload={
                "paper_id": element.paper_id,
                "kind": element.kind.value,
                "image_sha256": sha,
                "element": _payload(element),
            },
        )

    def _known_vectors(self, unfinished: str) -> dict[str, list[float]]:
        """Image vectors of the index in use and of a build that was interrupted, so that no image is embedded twice."""
        known: dict[str, list[float]] = {}
        try:
            names = {self._current(), unfinished}
        except VisualIndexMissing:
            names = {unfinished}
        for name in names:
            if self._client.collection_exists(name):
                known |= self._vectors_in(name)
        return known

    def _vectors_in(self, collection: str) -> dict[str, list[float]]:
        info = self._client.get_collection(collection)
        if (info.config.metadata or {}).get("model") != self._embedder.name:
            return {}
        known: dict[str, list[float]] = {}
        offset = None
        while True:
            points, offset = self._client.scroll(
                collection, limit=256, offset=offset, with_payload=["image_sha256"], with_vectors=["image"]
            )
            for point in points:
                vector = (point.vector or {}).get("image") if isinstance(point.vector, dict) else None
                if vector and point.payload and point.payload.get("image_sha256"):
                    known[point.payload["image_sha256"]] = vector  # type: ignore[assignment]
            if offset is None:
                return known

    def _is_complete(self, collection: str, expected: int) -> bool:
        return self._client.collection_exists(collection) and self._client.count(collection).count == expected

    def _activate(self, collection: str) -> None:
        previous = {a.collection_name for a in self._client.get_aliases().aliases if a.alias_name == ALIAS}
        create = q.CreateAliasOperation(create_alias=q.CreateAlias(collection_name=collection, alias_name=ALIAS))
        drop = [q.DeleteAliasOperation(delete_alias=q.DeleteAlias(alias_name=ALIAS))] if previous else []
        self._client.update_collection_aliases([*drop, create])
        for old in previous - {collection}:
            self._client.delete_collection(old)

    def _current(self) -> str:
        """Asked every time, because another process may have rebuilt the index."""
        for alias in self._client.get_aliases().aliases:
            if alias.alias_name == ALIAS:
                return alias.collection_name
        raise VisualIndexMissing("figures and tables have not been indexed yet")

    # --- Searching ---

    async def search(self, request: VisualSearchRequest) -> list[RetrievedVisual]:
        unknown = set(request.kinds) - {kind.value for kind in VISUAL_KINDS}
        if unknown or not request.kinds:
            raise ValueError(f"kinds must be 'figure', 'table' or both, not {sorted(request.kinds)}")
        collection = await asyncio.to_thread(self._current)
        condition = await asyncio.to_thread(self._condition, request.filter, request.kinds)
        if condition is None:
            return []
        searches: list[tuple[q.Prefetch, float]] = []
        pool = max(_POOL, request.top_k)
        if self._weights["image"] > 0:
            vector = await self._embedder.embed_query(request.query)
            searches.append(
                (q.Prefetch(query=vector, using="image", filter=condition, limit=pool), self._weights["image"])
            )
        indices, values = query_vector(request.query)
        if self._weights["caption"] > 0 and indices:
            sparse = q.SparseVector(indices=indices, values=values)
            searches.append(
                (q.Prefetch(query=sparse, using="caption", filter=condition, limit=pool), self._weights["caption"])
            )
        if not searches:
            return []
        rankings = await asyncio.gather(
            *(asyncio.to_thread(self._ranking, collection, prefetch) for prefetch, _ in searches)
        )
        return _fuse(rankings, [weight for _, weight in searches], request.top_k)

    def _ranking(self, collection: str, search: q.Prefetch) -> list[q.ScoredPoint]:
        return self._client.query_points(
            collection,
            query=search.query,  # type: ignore[arg-type]
            using=search.using,
            query_filter=search.filter,
            limit=search.limit or _POOL,
            with_payload=["element"],
        ).points

    def _condition(self, wanted: RetrievalFilter, kinds: Sequence[str]) -> q.Filter | None:
        """None means that no paper can match."""
        papers = None if wanted.paper_ids is None else set(wanted.paper_ids)
        if wanted.year_from is not None or wanted.year_to is not None:
            if self._papers_in_years is None:
                raise ValueError("this index was opened without publication years")
            in_years = set(self._papers_in_years(wanted.year_from, wanted.year_to))
            papers = in_years if papers is None else papers & in_years
        if papers is not None and not papers:
            return None
        must: list[Any] = [q.FieldCondition(key="kind", match=q.MatchAny(any=sorted(set(kinds))))]
        if papers is not None:
            must.append(q.FieldCondition(key="paper_id", match=q.MatchAny(any=sorted(papers))))
        return q.Filter(must=must)


def _fuse(rankings: Sequence[list[q.ScoredPoint]], weights: Sequence[float], top_k: int) -> list[RetrievedVisual]:
    """Done here and not in Qdrant so that equal scores are always broken the same way, by element id."""
    scores: dict[str, float] = {}
    payloads: dict[str, Any] = {}
    for ranking, weight in zip(rankings, weights, strict=True):
        for rank, point in enumerate(ranking, start=1):
            element = (point.payload or {})["element"]
            key = element["element_id"]
            payloads[key] = element
            scores[key] = scores.get(key, 0.0) + weight / (RRF_K + rank)
    best = sorted(scores, key=lambda key: (-scores[key], key))[:top_k]
    return [
        RetrievedVisual(rank=rank, element=DocumentElement.model_validate(payloads[key]), score=scores[key])
        for rank, key in enumerate(best, start=1)
    ]


def _sha(images: dict[str, tuple[str, Path]], element: DocumentElement) -> str:
    """Empty when the element has no picture."""
    return images[element.element_id][0] if element.element_id in images else ""


def _payload(element: DocumentElement) -> dict[str, Any]:
    return element.model_dump(mode="json")


def _text(element: DocumentElement) -> str:
    """Printed text only: label, caption, footnote and table cells."""
    parts = [element.label, element.caption, element.text, element.footnote]
    if element.table and element.table.cells and not element.text:
        parts += [cell.text for cell in element.table.cells]
    return "\n".join(part for part in parts if part)
