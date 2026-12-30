"""Parsed papers: pages, elements, tables, figures and chunks. Produced by ingestion only."""

from __future__ import annotations

from enum import StrEnum
from typing import Self

from pydantic import Field, model_validator

from .base import BBox, ChunkId, Contract, ElementId, PaperId, Score01, Sha256, UtcDatetime


class ElementKind(StrEnum):
    TITLE = "title"
    HEADING = "heading"
    PARAGRAPH = "paragraph"
    LIST = "list"
    EQUATION = "equation"
    CODE = "code"
    FIGURE = "figure"  # photographs, diagrams, architecture drawings and charts
    TABLE = "table"
    FOOTNOTE = "footnote"
    REFERENCE = "reference"
    FURNITURE = "furniture"  # running headers, page numbers, logos: kept for inspection, never indexed


# What the text passages are made of.
BODY_KINDS = frozenset(
    {
        ElementKind.PARAGRAPH,
        ElementKind.LIST,
        ElementKind.EQUATION,
        ElementKind.CODE,
        ElementKind.FOOTNOTE,
        ElementKind.REFERENCE,
    }
)
VISUAL_KINDS = frozenset({ElementKind.FIGURE, ElementKind.TABLE})


class PageRegion(Contract):
    """A place in the original PDF. ``page`` is the 1-based position in the file, which is what PDF viewers use."""

    page: int = Field(ge=1)
    page_label: str | None = Field(default=None, description="Page number printed by the publisher, e.g. '4380'.")
    bbox: BBox


class TableCell(Contract):
    row: int = Field(ge=0)
    col: int = Field(ge=0)
    text: str
    row_span: int = Field(default=1, ge=1)
    col_span: int = Field(default=1, ge=1)
    is_header: bool = False


class TableData(Contract):
    """``cells`` is empty when the parser found the table but could not recover its grid."""

    n_rows: int = Field(ge=0)
    n_cols: int = Field(ge=0)
    cells: list[TableCell] = []
    html: str | None = None

    @property
    def is_structured(self) -> bool:
        return bool(self.cells)

    @model_validator(mode="after")
    def _cells_fit(self) -> Self:
        for cell in self.cells:
            if cell.row + cell.row_span > self.n_rows or cell.col + cell.col_span > self.n_cols:
                raise ValueError(f"cell ({cell.row}, {cell.col}) lies outside the table")
        return self


class DocumentElement(Contract):
    """One block of a paper in reading order. ``text`` is text printed in the PDF, never model output."""

    element_id: ElementId
    paper_id: PaperId
    kind: ElementKind
    order: int = Field(ge=0)
    region: PageRegion
    text: str = ""
    section_path: list[str] = []
    label: str | None = Field(default=None, description="Normalised label: 'Figure 2', 'Table S1'.")
    caption: str | None = None
    caption_region: PageRegion | None = None
    footnote: str | None = None
    image_path: str | None = Field(default=None, description="Crop, relative to the paper's directory.")
    table: TableData | None = None
    continues_previous: bool = False
    text_match: Score01 | None = Field(
        default=None, description="Share of this element's words also found by PyMuPDF inside the same region."
    )

    @model_validator(mode="after")
    def _belongs_to_paper(self) -> Self:
        if not self.element_id.startswith(f"{self.paper_id}-"):
            raise ValueError("element_id must start with its paper_id")
        if self.table is not None and self.kind is not ElementKind.TABLE:
            raise ValueError("only table elements carry table data")
        return self


class PageInfo(Contract):
    page: int = Field(ge=1)
    page_label: str | None = None
    width_pt: float = Field(gt=0)
    height_pt: float = Field(gt=0)
    word_count: int = Field(ge=0)


class ParserInfo(Contract):
    name: str
    version: str
    options: dict[str, str] = {}


class ParsedDocument(Contract):
    schema_version: str
    paper_id: PaperId
    title: str
    pdf_sha256: Sha256
    parser: ParserInfo
    parsed_at: UtcDatetime
    pages: list[PageInfo]
    elements: list[DocumentElement]
    warnings: list[str] = []

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        ids = [element.element_id for element in self.elements]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate element ids")
        pages = {page.page for page in self.pages}
        for element in self.elements:
            if element.region.page not in pages:
                raise ValueError(f"{element.element_id} points to a page that does not exist")
        return self

    def element(self, element_id: str) -> DocumentElement:
        return next(e for e in self.elements if e.element_id == element_id)


class ChunkKind(StrEnum):
    TEXT = "text"
    CAPTION = "caption"
    TABLE_TEXT = "table_text"  # the table flattened to plain text, as an ordinary PDF-to-text RAG would see it


class ChunkSpan(Contract):
    """Maps ``chunk.text[start:end]`` back to the element and page it was copied from."""

    start: int = Field(ge=0)
    end: int = Field(gt=0)
    element_id: ElementId
    region: PageRegion


class Chunk(Contract):
    """The unit of text retrieval. Every character except separators is covered by exactly one span."""

    chunk_id: ChunkId
    paper_id: PaperId
    kind: ChunkKind
    order: int = Field(ge=0)
    text: str = Field(min_length=1)
    section_path: list[str] = []
    label: str | None = None
    token_count: int = Field(ge=1)
    spans: list[ChunkSpan] = Field(min_length=1)

    @model_validator(mode="after")
    def _spans_valid(self) -> Self:
        cursor = 0
        for span in self.spans:
            if span.start < cursor or span.end <= span.start or span.end > len(self.text):
                raise ValueError(f"{self.chunk_id}: spans must be ordered, non-overlapping and inside the text")
            cursor = span.end
        return self

    @property
    def pages(self) -> list[int]:
        return sorted({span.region.page for span in self.spans})
