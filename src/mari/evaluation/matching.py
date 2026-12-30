"""Deciding whether something the system found is the evidence the answer key points at.

Gold evidence names a page plus a quotation or a figure/table label, never one of our own ids. Matching therefore has to
survive different chunk sizes and parsers. A quotation counts as found when at least half of it is in the passage.
"""

from __future__ import annotations

import base64
import io
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property, lru_cache
from typing import Protocol

import pymupdf
from PIL import Image

from ..contracts.benchmark import GoldEvidence
from ..contracts.documents import VISUAL_KINDS, Chunk, ChunkKind, DocumentElement, ElementKind
from ..contracts.evidence import EvidenceKind, EvidenceRecord
from ..contracts.labels import normalise_label
from ..db.repository import Repository
from ..storage import PaperFiles

QUOTE_SHARE = 0.5
ON_PAGE_SHARE = 0.8
IMAGE_SIDE = 1600
_SHINGLE = 8


def squash(text: str) -> str:
    """Letters and digits only: line breaks, hyphens, ligatures and spacing differ between PDF readers."""
    return re.sub(r"[\W_]", "", unicodedata.normalize("NFKC", text).casefold())


def share_found(quote: str, text: str) -> float:
    """How much of ``quote`` occurs in ``text``, from 0 to 1, as the share of its 8-character pieces."""
    needle, hay = squash(quote), squash(text)
    if not needle:
        return 0.0
    if needle in hay:
        return 1.0
    pieces = {needle[i : i + _SHINGLE] for i in range(len(needle) - _SHINGLE + 1)}
    return sum(piece in hay for piece in pieces) / len(pieces) if pieces else 0.0


@dataclass(frozen=True)
class Found:
    """One retrieved or cited item, reduced to what matching needs."""

    paper_id: str
    pages: tuple[int, ...]
    text: str
    label: str | None
    table_values: bool = False  # the cells of a table, not only its caption or a sentence that names it

    @classmethod
    def from_chunk(cls, chunk: Chunk) -> Found:
        values = chunk.kind is ChunkKind.TABLE_TEXT
        return cls(chunk.paper_id, tuple(chunk.pages), chunk.text, chunk.label, values)

    @classmethod
    def from_element(cls, element: DocumentElement) -> Found:
        text = "\n".join(part for part in (element.caption, element.text) if part)
        return cls(element.paper_id, (element.region.page,), text, element.label, element.kind is ElementKind.TABLE)

    @classmethod
    def from_evidence(cls, record: EvidenceRecord) -> Found:
        pages = tuple(sorted({region.page for region in record.locator.regions}))
        return cls(record.paper_id, pages, record.quote, record.locator.label)


def matches(found: Found, gold: GoldEvidence) -> bool:
    if found.paper_id != gold.paper_id:
        return False
    if gold.label and found.label and normalise_label(found.label) == gold.label:
        return True
    return bool(gold.quote) and share_found(gold.quote or "", found.text) >= QUOTE_SHARE


def on_gold_page(found: Found, gold: GoldEvidence) -> bool:
    return found.paper_id == gold.paper_id and gold.page in found.pages


class Sources(Protocol):
    """Read access to the ingested papers."""

    def found(self, item_id: str) -> Found | None: ...

    def page_text(self, paper_id: str, page: int) -> str: ...

    def caption_page(self, element_id: str) -> int | None: ...

    def record(self, evidence_id: str) -> EvidenceRecord | None:
        """The evidence with this id, without what a model read from the image."""

    def image(self, element_id: str) -> str | None:
        """The crop of a figure or table as a data URI."""


class StoredSources:
    """The database for chunks and elements; the original PDFs, read again, for checking locations."""

    def __init__(self, repository: Repository, files: PaperFiles) -> None:
        self._repository = repository
        self._files = files
        self.found = lru_cache(maxsize=None)(self._found)
        self.page_text = lru_cache(maxsize=2000)(self._page_text)

    def _found(self, item_id: str) -> Found | None:
        if chunks := self._repository.chunk_window(item_id):
            return Found.from_chunk(chunks[0])
        element = self._repository.element(item_id)
        return Found.from_element(element) if element else None

    @cached_property
    def _records(self) -> dict[str, EvidenceRecord]:
        """Every passage, figure and table of the corpus by the evidence id that the agents give it."""
        records = [EvidenceRecord.from_chunk(chunk) for chunk in self._repository.chunks()]
        for paper_id in self._repository.paper_ids():
            for element in self._repository.elements(paper_id, kinds=VISUAL_KINDS):
                # A very long table is cited by its caption alone.
                records += [EvidenceRecord.from_visual(e) for e in (element, element.model_copy(update={"text": ""}))]
        return {record.evidence_id: record for record in records}

    def record(self, evidence_id: str) -> EvidenceRecord | None:
        return self._records.get(evidence_id) or self._repository.evidence([evidence_id]).get(evidence_id)

    def caption_page(self, element_id: str) -> int | None:
        element = self._repository.element(element_id)
        return element.caption_region.page if element and element.caption_region else None

    def image(self, element_id: str) -> str | None:
        element = self._repository.element(element_id)
        path = self._files.image(element) if element and element.kind in VISUAL_KINDS else None
        if path is None or not path.is_file():
            return None
        with Image.open(path) as picture:
            picture = picture.convert("RGB")
            picture.thumbnail((IMAGE_SIDE, IMAGE_SIDE))
            data = io.BytesIO()
            picture.save(data, "JPEG", quality=85)
        return "data:image/jpeg;base64," + base64.b64encode(data.getvalue()).decode()

    def _page_text(self, paper_id: str, page: int) -> str:
        with pymupdf.open(self._files.pdf(paper_id)) as pdf:
            return pdf[page - 1].get_text() if 1 <= page <= len(pdf) else ""


def words(text: str) -> set[str]:
    """Single values and words. Brackets, slashes and cell borders separate them."""
    return {word for word in map(squash, re.split(r"[\s|/;,()\[\]\u00b1]+", text)) if word}


def quote_is_on_page(record: EvidenceRecord, sources: Sources) -> bool | None:
    """Does the cited text occur on the cited page of the original PDF, read without our parser?

    None when there is no text to look for, as for a figure without a caption. A table is compared value by value too,
    because a PDF stores its cells in another order than we do. A caption may stand on the page after its figure.
    """
    if not squash(record.quote):
        return None
    pages = {region.page for region in record.locator.regions}
    if record.kind is not EvidenceKind.TEXT and (page := sources.caption_page(record.locator.element_id)):
        pages.add(page)
    text = "\n".join(sources.page_text(record.paper_id, page) for page in sorted(pages))
    if share_found(record.quote, text) >= ON_PAGE_SHARE:
        return True
    if record.kind is not EvidenceKind.TABLE:
        return False
    wanted = words(record.quote)
    return len(wanted & words(text)) >= ON_PAGE_SHARE * len(wanted)


def gold_hits(items: Sequence[Found | None], gold: Sequence[GoldEvidence]) -> list[set[int]]:
    """For each retrieved item, the gold evidence it contains, as positions in ``gold``."""
    return [{i for i, g in enumerate(gold) if item is not None and matches(item, g)} for item in items]
