"""The marked areas of the figures and tables of the whole corpus. Skipped until the papers are ingested."""

from __future__ import annotations

from itertools import combinations

import pytest

from mari.config import get_settings
from mari.contracts.documents import ElementKind, ParsedDocument
from mari.ingestion.pdf import PdfFile
from mari.ingestion.regions import area, ink_share, shared
from mari.storage import PaperFiles

PAPERS = get_settings().papers_dir
FOUND = sorted(p.name for p in PAPERS.glob("PMC*") if PaperFiles(PAPERS).document(p.name).is_file())


@pytest.mark.skipif(not FOUND, reason="no ingested papers")
def test_areas_are_not_blank_and_not_shared():
    files = PaperFiles(PAPERS)
    blank, double = [], []
    for paper_id in FOUND:
        document = ParsedDocument.model_validate_json(files.document(paper_id).read_text(encoding="utf-8"))
        found = [e for e in document.elements if e.kind in (ElementKind.FIGURE, ElementKind.TABLE) and e.label]
        with PdfFile(files.pdf(paper_id)) as pdf:
            for element in found:
                page, box = element.region.page, element.region.bbox.as_tuple()
                if ink_share(pdf, page, box) < 0.002 or area(box) < 0.002:
                    blank.append(element.element_id)
        for a, b in combinations(found, 2):
            if a.region.page == b.region.page:
                first, second = a.region.bbox.as_tuple(), b.region.bbox.as_tuple()
                if shared(first, second) > 0.2 * min(area(first), area(second)):
                    double.append((a.element_id, b.element_id))
    assert not blank
    assert not double
