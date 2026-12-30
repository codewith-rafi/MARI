"""The frozen corpus manifest (``data/corpus/manifest.json``)."""

from __future__ import annotations

from datetime import date
from typing import Any

from pydantic import ConfigDict

from .base import Contract, PaperId, Sha256


class CorpusPaper(Contract):
    # The manifest is owned by the corpus work and may carry extra descriptive fields.
    model_config = ConfigDict(extra="allow")

    paper_id: PaperId
    title: str
    authors: list[str] = []
    journal: str | None = None
    year: int | None = None
    doi: str | None = None
    license: str
    license_url: str | None = None
    derivatives_allowed: bool = True
    landing_page: str | None = None
    pdf_url: str
    xml_url: str | None = None
    pdf_sha256: Sha256
    xml_sha256: Sha256 | None = None
    pdf_pages: int | None = None
    n_figures: int | None = None
    n_tables: int | None = None


class CorpusManifest(Contract):
    model_config = ConfigDict(extra="allow")

    corpus_version: str
    corpus_sha256: Sha256
    frozen_on: date
    papers: list[CorpusPaper]

    def by_id(self) -> dict[str, CorpusPaper]:
        return {paper.paper_id: paper for paper in self.papers}


JsonDict = dict[str, Any]
