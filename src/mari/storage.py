"""Where a paper's files live on disk: ``data/papers/<paper_id>/``."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .contracts.documents import DocumentElement


@dataclass(frozen=True)
class PaperFiles:
    root: Path

    def directory(self, paper_id: str) -> Path:
        return self.root / paper_id

    def pdf(self, paper_id: str) -> Path:
        """The untouched original."""
        return self.directory(paper_id) / "original.pdf"

    def document(self, paper_id: str) -> Path:
        return self.directory(paper_id) / "document.json"

    def chunks(self, paper_id: str) -> Path:
        return self.directory(paper_id) / "chunks.jsonl"

    def parser_output(self, paper_id: str) -> Path:
        return self.directory(paper_id) / "mineru.zip"

    def image(self, element: DocumentElement) -> Path | None:
        if element.image_path is None:
            return None
        directory = self.directory(element.paper_id).resolve()
        path = (directory / element.image_path).resolve()
        return path if path.is_relative_to(directory) else None
