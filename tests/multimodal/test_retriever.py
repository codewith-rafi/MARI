from __future__ import annotations

import os
from pathlib import Path

import pytest
from PIL import Image
from qdrant_client import QdrantClient

from mari.contracts.retrieval import RetrievalFilter, VisualSearchRequest
from mari.multimodal import QdrantVisualRetriever, VisualIndexMissing
from mari.multimodal.lexical import words
from mari.storage import PaperFiles

from .helpers import figure, paragraph, picture, table, table_data


class ColourEmbedder:
    """Stands in for the image-text model: it knows the colours red, green and blue."""

    name = "colours"
    dimension = 3

    def __init__(self) -> None:
        self.embedded: list[Path] = []

    async def embed_images(self, paths):
        self.embedded += paths
        return [[channel / 255 + 0.01 for channel in Image.open(path).getpixel((0, 0))] for path in paths]

    async def embed_query(self, text):
        return [1.0 if colour in text else 0.01 for colour in ("red", "green", "blue")]


@pytest.fixture(params=["memory", pytest.param("server", marks=pytest.mark.services)])
def client(request):
    if request.param == "memory":
        yield QdrantClient(":memory:")
        return
    client = QdrantClient(url=os.environ.get("MARI_TEST_QDRANT_URL", "http://localhost:6399"))
    try:
        client.get_collections()
    except Exception:  # never the real one on port 6333, because this test deletes its collections
        pytest.skip("needs an empty Qdrant on port 6399, or MARI_TEST_QDRANT_URL")
    yield client
    for collection in client.get_collections().collections:
        if collection.name.startswith("mari_visuals"):
            client.delete_collection(collection.name)


@pytest.fixture
def elements(tmp_path):
    for paper, colour in (("PMC1", "red"), ("PMC2", "green"), ("PMC3", "blue")):
        picture(tmp_path / paper / "a.png", color=colour if colour != "green" else "#00ff00")
    return [
        figure("Fig. 1 Architecture of the encoder.", paper="PMC1", image="a.png"),
        figure("Fig. 1 ROC curves on MIMIC-CXR.", paper="PMC2", image="a.png"),
        figure("Fig. 1 Training loss.", paper="PMC3", image="a.png"),
        table(table_data([["Model", "AUROC"], ["CheXagent", "0.81"]]), "Table 1. Zero-shot results."),
        paragraph("Not a figure."),
    ]


def build(client, tmp_path, embedder=None, **weights):
    years = {"PMC1": 2023, "PMC2": 2024, "PMC3": 2025}

    def papers_in_years(first, last):
        return [p for p, y in years.items() if (first or 0) <= y <= (last or 9999)]

    return QdrantVisualRetriever(client, embedder or ColourEmbedder(), PaperFiles(tmp_path), papers_in_years, **weights)


async def ids(retriever, query, **fields):
    return [hit.element.element_id for hit in await retriever.search(VisualSearchRequest(query=query, **fields))]


async def test_finds_by_image_caption_and_cells(client, tmp_path, elements):
    retriever = build(client, tmp_path)
    await retriever.index(elements)
    assert (await ids(retriever, "a blue picture"))[0] == "PMC3-fig-1"
    assert (await ids(retriever, "MIMIC CXR curves"))[0] == "PMC2-fig-1"
    assert (await ids(retriever, "CheXagent"))[0] == "PMC1-tab-1"
    hits = await retriever.search(VisualSearchRequest(query="MIMIC CXR", top_k=2))
    assert [hit.rank for hit in hits] == [1, 2]
    assert hits[0].element == elements[1]


async def test_filters(client, tmp_path, elements):
    retriever = build(client, tmp_path)
    await retriever.index(elements)
    assert await ids(retriever, "CheXagent", kinds=["table"]) == ["PMC1-tab-1"]
    assert "PMC1-tab-1" not in await ids(retriever, "CheXagent", kinds=["figure"])
    only = await ids(retriever, "a blue picture", filter=RetrievalFilter(paper_ids=["PMC1"]))
    assert only and all(i.startswith("PMC1") for i in only)
    recent = await ids(retriever, "red", filter=RetrievalFilter(year_from=2024))
    assert set(recent) == {"PMC2-fig-1", "PMC3-fig-1"}
    assert await ids(retriever, "red", filter=RetrievalFilter(paper_ids=["PMC1"], year_from=2024)) == []
    with pytest.raises(ValueError, match="kinds"):
        await ids(retriever, "red", kinds=["paragraph"])


async def test_weights_switch_a_ranking_off(client, tmp_path, elements):
    captions = build(client, tmp_path, image_weight=0)
    await captions.index(elements)
    assert await ids(captions, "a blue picture") == []
    images = build(client, tmp_path, caption_weight=0)
    assert (await ids(images, "MIMIC-CXR blue"))[0] == "PMC3-fig-1"
    assert captions.index_version != images.index_version


async def test_reindexing_replaces_and_reuses_vectors(client, tmp_path, elements):
    embedder = ColourEmbedder()
    retriever = build(client, tmp_path, embedder)
    await retriever.index(elements)
    first = retriever.index_version
    assert len(embedder.embedded) == 3
    await retriever.index(elements)
    assert retriever.index_version == first

    picture(tmp_path / "PMC3" / "a.png", color="yellow")
    await retriever.index(elements[1:])
    assert len(embedder.embedded) == 4
    assert retriever.index_version != first
    assert "PMC1-fig-1" not in await ids(retriever, "red architecture encoder")
    assert len([c for c in client.get_collections().collections if c.name.startswith("mari_visuals")]) == 1


async def test_interrupted_build_continues(client, tmp_path, elements, monkeypatch):
    embedder = ColourEmbedder()
    retriever = build(client, tmp_path, embedder)
    monkeypatch.setattr("mari.multimodal.retriever._BATCH", 1)
    broken = ColourEmbedder()

    async def fail_on_third(paths):
        if len(broken.embedded) == 2:
            raise KeyboardInterrupt
        return await ColourEmbedder.embed_images(broken, paths)

    broken.embed_images = fail_on_third
    with pytest.raises(KeyboardInterrupt):
        await build(client, tmp_path, broken).index(elements)
    with pytest.raises(VisualIndexMissing):
        await ids(retriever, "red")
    await retriever.index(elements)
    assert len(embedder.embedded) == 1
    assert (await ids(retriever, "a blue picture"))[0] == "PMC3-fig-1"


async def test_search_before_indexing(client, tmp_path):
    # The tools report a ConnectionError as "unavailable", which stops an experiment instead of looking like no result.
    with pytest.raises(ConnectionError, match="not been indexed"):
        await ids(build(client, tmp_path), "anything")


def test_names_are_found_in_either_spelling():
    assert words("The MIMIC-CXR dataset") == ["mimic-cxr", "mimic", "cxr", "dataset"]
