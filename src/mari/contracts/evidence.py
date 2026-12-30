"""Evidence records: the only thing an answer is allowed to cite."""

from __future__ import annotations

import re
import unicodedata
from enum import StrEnum
from typing import Self

from pydantic import Field, model_validator

from .base import ChunkId, Contract, ElementId, EvidenceId, PaperId, short_hash
from .documents import Chunk, DocumentElement, ElementKind, PageRegion


class EvidenceKind(StrEnum):
    TEXT = "text"
    TABLE = "table"
    FIGURE = "figure"


class SourceLocator(Contract):
    """Everything the interface needs to open the original PDF at the right place."""

    paper_id: PaperId
    element_id: ElementId
    regions: list[PageRegion] = Field(min_length=1)
    label: str | None = None
    section_path: list[str] = []
    chunk_id: ChunkId | None = None

    @property
    def page(self) -> int:
        return self.regions[0].page


class ReadingCheck(StrEnum):
    MATCHED = "matched"  # the value was also found in the PDF's own text (table cell, caption or body)
    PRINTED = "printed"  # printed inside the figure, but not that it belongs to this name. Never treated as matched
    MISMATCHED = "mismatched"  # the PDF's text gives a different value
    UNCHECKED = "unchecked"  # nothing in the text to compare with, e.g. a bar height read by eye


class VisualReading(Contract):
    """One value or label a VLM says it can see in a figure or table."""

    name: str
    value: str
    unit: str | None = None
    check: ReadingCheck = ReadingCheck.UNCHECKED
    matched_element_id: ElementId | None = None

    @model_validator(mode="after")
    def _match_has_source(self) -> Self:
        if self.check is ReadingCheck.MATCHED and self.matched_element_id is None:
            raise ValueError("a matched reading must name the element it was matched in")
        return self


class VisualInterpretation(Contract):
    """VLM output about one figure or table. Derived content: it never replaces ``quote``."""

    element_id: ElementId
    model: str
    prompt_sha: str
    question: str | None = None
    description: str
    readings: list[VisualReading] = []


class EvidenceRecord(Contract):
    """A passage, table or figure copied from one paper, with its exact location.

    ``quote`` is always text that is printed in the PDF. For a figure it is the caption.
    What a VLM adds lives in ``interpretation`` so that the two can never be confused.
    """

    evidence_id: EvidenceId
    paper_id: PaperId
    kind: EvidenceKind
    quote: str
    locator: SourceLocator
    interpretation: VisualInterpretation | None = None

    @staticmethod
    def make_id(paper_id: str, element_id: str, quote: str) -> str:
        return f"ev-{short_hash(paper_id, element_id, quote)}"

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.locator.paper_id != self.paper_id:
            raise ValueError("locator points to another paper")
        if self.kind is EvidenceKind.TEXT and not self.quote.strip():
            raise ValueError("text evidence needs a quote")
        if self.evidence_id != self.make_id(self.paper_id, self.locator.element_id, self.quote):
            raise ValueError("evidence_id does not match its content; build records with the helpers")
        if self.interpretation and self.interpretation.element_id != self.locator.element_id:
            raise ValueError("interpretation is about a different element")
        return self

    @classmethod
    def from_chunk(cls, chunk: Chunk, start: int = 0, end: int | None = None) -> EvidenceRecord:
        """Cite ``chunk.text[start:end]``. The location is narrowed to the elements that range touches."""
        end = len(chunk.text) if end is None else end
        spans = [span for span in chunk.spans if span.start < end and span.end > start]
        if not spans:
            raise ValueError("the requested range contains no source text")
        quote = chunk.text[start:end].strip()
        first = spans[0]
        return cls(
            evidence_id=cls.make_id(chunk.paper_id, first.element_id, quote),
            paper_id=chunk.paper_id,
            kind=EvidenceKind.TABLE if chunk.kind == "table_text" else EvidenceKind.TEXT,
            quote=quote,
            locator=SourceLocator(
                paper_id=chunk.paper_id,
                element_id=first.element_id,
                regions=[span.region for span in spans],
                label=chunk.label,
                section_path=chunk.section_path,
                chunk_id=chunk.chunk_id,
            ),
        )

    @classmethod
    def from_visual(
        cls, element: DocumentElement, interpretation: VisualInterpretation | None = None
    ) -> EvidenceRecord:
        if element.kind not in (ElementKind.FIGURE, ElementKind.TABLE):
            raise ValueError("from_visual expects a figure or a table")
        parts = [element.caption, element.text if element.kind is ElementKind.TABLE else None]
        quote = "\n".join(part for part in parts if part)
        return cls(
            evidence_id=cls.make_id(element.paper_id, element.element_id, quote),
            paper_id=element.paper_id,
            kind=EvidenceKind.TABLE if element.kind is ElementKind.TABLE else EvidenceKind.FIGURE,
            quote=quote,
            locator=SourceLocator(
                paper_id=element.paper_id,
                element_id=element.element_id,
                regions=[element.region, *([element.caption_region] if element.caption_region else [])],
                label=element.label,
                section_path=element.section_path,
            ),
            interpretation=interpretation,
        )


def normalise_for_match(text: str) -> str:
    """Fold differences a PDF introduces (ligatures, curly quotes, dashes, line-break hyphens, spacing)."""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\u00ad", "")
    text = re.sub(r"[\u2010-\u2015\u2212]", "-", text)
    text = re.sub(r"[\u2018\u2019\u201a\u2032]", "'", text)
    text = re.sub(r"[\u201c\u201d\u201e\u2033]", '"', text)
    text = re.sub(r"(?<=\w)-\s+(?=\w)", "-", text)
    return re.sub(r"\s+", " ", text).strip().casefold()


def quote_is_in(quote: str, source: str) -> bool:
    """Deterministic check that a quotation really occurs in the source text."""
    needle = normalise_for_match(quote)
    return bool(needle) and needle in normalise_for_match(source)
