from __future__ import annotations

from datetime import UTC, datetime

import pytest

from mari.contracts.base import BBox
from mari.contracts.corpus import CorpusPaper
from mari.contracts.documents import (
    Chunk,
    ChunkKind,
    ChunkSpan,
    DocumentElement,
    ElementKind,
    PageInfo,
    PageRegion,
    ParsedDocument,
    ParserInfo,
)


def region(page: int = 1, y0: float = 0.1, y1: float = 0.2) -> PageRegion:
    return PageRegion(page=page, bbox=BBox(x0=0.1, y0=y0, x1=0.9, y1=y1))


@pytest.fixture
def chunk() -> Chunk:
    first, second = "The model was trained on MIMIC-CXR.", "It reached an F1 score of 0.81."
    return Chunk(
        chunk_id="PMC1-c0001",
        paper_id="PMC1",
        kind=ChunkKind.TEXT,
        order=0,
        text=f"{first}\n{second}",
        token_count=16,
        section_path=["Results"],
        spans=[
            ChunkSpan(start=0, end=len(first), element_id="PMC1-p001-b001", region=region(1)),
            ChunkSpan(
                start=len(first) + 1,
                end=len(first) + 1 + len(second),
                element_id="PMC1-p002-b000",
                region=region(2),
            ),
        ],
    )


@pytest.fixture
def figure() -> DocumentElement:
    return DocumentElement(
        element_id="PMC1-fig-1",
        paper_id="PMC1",
        kind=ElementKind.FIGURE,
        order=1,
        region=region(2, 0.3, 0.6),
        label="Figure 1",
        caption="Fig. 1 Overview of the model.",
        image_path="images/PMC1-fig-1.png",
    )


@pytest.fixture
def paper() -> CorpusPaper:
    return CorpusPaper(
        paper_id="PMC1",
        title="A chest X-ray model",
        authors=["Ada Example"],
        year=2025,
        license="CC BY",
        pdf_url="https://example.org/PMC1.pdf",
        pdf_sha256="0" * 64,
    )


@pytest.fixture
def document(chunk: Chunk, figure: DocumentElement) -> ParsedDocument:
    paragraphs = [
        DocumentElement(
            element_id=span.element_id,
            paper_id="PMC1",
            kind=ElementKind.PARAGRAPH,
            order=order,
            region=span.region,
            text=chunk.text[span.start : span.end],
        )
        for order, span in zip((0, 2), chunk.spans, strict=True)
    ]
    return ParsedDocument(
        schema_version="1.0",
        paper_id="PMC1",
        title="A chest X-ray model",
        pdf_sha256="0" * 64,
        parser=ParserInfo(name="mineru", version="4.5.2"),
        parsed_at=datetime(2026, 12, 25, tzinfo=UTC),
        pages=[PageInfo(page=n, width_pt=595, height_pt=790, word_count=10) for n in (1, 2)],
        elements=[paragraphs[0], figure, paragraphs[1]],
    )
