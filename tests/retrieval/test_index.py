from __future__ import annotations

import math
import uuid
from collections import Counter
from collections.abc import AsyncIterator

import pytest
from qdrant_client import AsyncQdrantClient

from mari.contracts.documents import Chunk, ChunkKind
from mari.contracts.evidence import EvidenceRecord
from mari.contracts.retrieval import RetrievalFilter, RetrievalMode, RetrievalRequest
from mari.retrieval.bm25 import tokenise
from mari.retrieval.errors import IndexNotReady, IndexUnavailable
from mari.retrieval.index import PaperInfo, QdrantPassageRetriever, searchable_text

from .fakes import BagOfWordsEmbedder, KeywordReranker

TEXTS = {
    "PMC1": ["Our model was trained on MIMIC-CXR.", "It reached an F1 score of 0.81.", "We thank the radiologists."],
    "PMC2": ["CheXpert images were resized.", "The decoder writes the report.", "The model reads retinal photographs."],
}
PAPERS = {"PMC1": PaperInfo("RadWriter for chest X-rays", 2023), "PMC2": PaperInfo("Eye reports", 2025)}


def make_chunks(template: Chunk) -> list[Chunk]:
    chunks = []
    for paper_id, texts in TEXTS.items():
        for n, text in enumerate(texts):
            span = template.spans[0].model_copy(
                update={"start": 0, "end": len(text), "element_id": f"{paper_id}-p001-b{n:03}"}
            )
            chunks.append(
                Chunk(
                    chunk_id=f"{paper_id}-c{n:04}",
                    paper_id=paper_id,
                    kind=template.kind,
                    order=n,
                    text=text,
                    section_path=["Methods"],
                    token_count=8,
                    spans=[span],
                )
            )
    return chunks


@pytest.fixture(params=["memory", pytest.param("server", marks=pytest.mark.services)])
async def client(request: pytest.FixtureRequest) -> AsyncIterator[AsyncQdrantClient]:
    client = AsyncQdrantClient(":memory:") if request.param == "memory" else AsyncQdrantClient("http://localhost:6333")
    yield client
    await client.close()


@pytest.fixture
async def alias(client: AsyncQdrantClient) -> AsyncIterator[str]:
    name = f"test_{uuid.uuid4().hex[:8]}"
    yield name
    for collection in (await client.get_collections()).collections:
        if collection.name.startswith(name):
            await client.delete_collection(collection.name)


def retriever(client: AsyncQdrantClient, alias: str, **options) -> QdrantPassageRetriever:
    options.setdefault("embedder", BagOfWordsEmbedder())
    return QdrantPassageRetriever(client, papers=PAPERS, alias=alias, **options)


async def test_dense_and_hybrid_find_the_passage(client, alias, chunk) -> None:
    index = retriever(client, alias)
    await index.index(make_chunks(chunk))
    for mode in RetrievalMode:
        results = await index.search(RetrievalRequest(query="F1 score 0.81", mode=mode, rerank=False, top_k=3))
        assert results[0].chunk.chunk_id == "PMC1-c0001"
        assert [r.rank for r in results] == [1, 2, 3]
        assert (results[0].scores.bm25 is None) == (mode is RetrievalMode.DENSE)
        assert results[0].scores.rerank is None
        assert EvidenceRecord.from_chunk(results[0].chunk).quote == TEXTS["PMC1"][1]


async def test_title_makes_our_model_findable(client, alias, chunk) -> None:
    index = retriever(client, alias)
    await index.index(make_chunks(chunk))
    results = await index.search(RetrievalRequest(query="RadWriter trained", rerank=False, top_k=1))
    assert results[0].chunk.chunk_id == "PMC1-c0000"
    assert "RadWriter" not in results[0].chunk.text


async def test_reranker_changes_the_order_and_sees_the_context(client, alias, chunk) -> None:
    reranker = KeywordReranker("CheXpert")
    index = retriever(client, alias, reranker=reranker)
    await index.index(make_chunks(chunk))
    results = await index.search(RetrievalRequest(query="F1 score model", top_k=2))
    assert results[0].chunk.chunk_id == "PMC2-c0000"
    assert results[0].scores.rerank == 0.9
    assert all(text.startswith(("RadWriter", "Eye reports")) for text in reranker.seen)


async def test_missing_reranker_is_an_error_not_a_silent_fallback(client, alias, chunk) -> None:
    index = retriever(client, alias)
    await index.index(make_chunks(chunk))
    with pytest.raises(ValueError, match="no reranker"):
        await index.search(RetrievalRequest(query="x", rerank=True))


async def test_filters(client, alias, chunk) -> None:
    index = retriever(client, alias)
    await index.index(make_chunks(chunk))

    async def papers(**wanted) -> set[str]:
        request = RetrievalRequest(query="model", rerank=False, filter=RetrievalFilter(**wanted))
        return {r.chunk.paper_id for r in await index.search(request)}

    assert await papers(year_from=2024) == {"PMC2"}
    assert await papers(year_to=2024) == {"PMC1"}
    assert await papers(paper_ids=["PMC1"]) == {"PMC1"}
    assert await papers(paper_ids=[]) == set()


async def test_interrupted_build_continues_and_rebuild_is_free(client, alias, chunk) -> None:
    embedder = BagOfWordsEmbedder()
    embedder.fail_after = 2
    index = retriever(client, alias, embedder=embedder, batch_size=2)
    with pytest.raises(RuntimeError):
        await index.index(make_chunks(chunk))
    with pytest.raises(IndexNotReady):
        await retriever(client, alias).open()

    embedder.fail_after = None
    await index.index(make_chunks(chunk))
    assert len(embedder.embedded) == 6
    await index.index(make_chunks(chunk))
    assert len(embedder.embedded) == 6


async def test_changed_text_gives_a_new_version_and_old_ones_can_go(client, alias, chunk) -> None:
    index = retriever(client, alias)
    await index.index(make_chunks(chunk))
    first = index.index_version
    await index.index(make_chunks(chunk)[:-1])
    assert index.index_version != first
    assert await retriever(client, alias).open() == index.index_version
    assert await index.drop_old_versions() == [f"{alias}_{first}"]


async def test_index_from_another_embedder_is_refused(client, alias, chunk) -> None:
    await retriever(client, alias).index(make_chunks(chunk))
    other = BagOfWordsEmbedder()
    other.name = "another-model"
    with pytest.raises(IndexNotReady, match="Build it again"):
        await retriever(client, alias, embedder=other).open()


async def test_stopped_database_is_reported() -> None:
    client = AsyncQdrantClient("http://localhost:1", check_compatibility=False)
    with pytest.raises(IndexUnavailable):
        await retriever(client, "any").search(RetrievalRequest(query="x", rerank=False))


@pytest.mark.services
async def test_server_bm25_equals_the_textbook_formula(chunk) -> None:
    client, alias = AsyncQdrantClient("http://localhost:6333"), f"test_{uuid.uuid4().hex[:8]}"
    index = retriever(client, alias)
    chunks = make_chunks(chunk)
    await index.index(chunks)
    query = "model trained report"
    found = await index.search(RetrievalRequest(query=query, rerank=False, top_k=6))
    docs = {c.chunk_id: tokenise(searchable_text(c, PAPERS[c.paper_id])) for c in chunks}
    mean = sum(map(len, docs.values())) / len(docs)
    for hit in found:
        tokens, score = docs[hit.chunk.chunk_id], 0.0
        counts = Counter(tokens)
        for term in tokenise(query):
            n = sum(term in d for d in docs.values())
            tf = counts[term]
            idf = math.log(1 + (len(docs) - n + 0.5) / (n + 0.5))
            score += idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * len(tokens) / mean))
        assert (hit.scores.bm25 or 0) == pytest.approx(score, rel=1e-4)
    await client.delete_collection(f"{alias}_{index.index_version}")
    await client.close()


async def test_a_table_is_found_by_its_caption(client, alias, chunk) -> None:
    caption, rows = make_chunks(chunk)[:2]
    table = [caption.spans[0].model_copy(update={"end": 5, "element_id": "PMC1-tab-1"})]
    caption = caption.model_copy(update={"kind": ChunkKind.CAPTION, "text": "Zebrafish results", "spans": table})
    rows = rows.model_copy(update={"kind": ChunkKind.TABLE_TEXT, "text": "A | 1", "spans": table})
    index = retriever(client, alias)
    await index.index([caption, rows])
    results = await index.search(RetrievalRequest(query="zebrafish", rerank=False))
    assert all(r.scores.bm25 for r in results)
    assert len(results) == 2
