"""From a PDF in the corpus to stored elements, crops and chunks. Safe to run again: finished work is reused."""

from __future__ import annotations

import hashlib
import shutil
from collections import Counter
from collections.abc import Callable
from pathlib import Path

from ..config import Settings
from ..contracts.base import SCHEMA_VERSION, canonical_json, utc_now
from ..contracts.corpus import CorpusManifest, CorpusPaper
from ..contracts.documents import Chunk, ElementKind, ParsedDocument, ParserInfo
from ..db.repository import Repository
from ..storage import PaperFiles
from .chunking import ChunkSettings, NeighbourSimilarity, chunk_document
from .mineru import ParserError, read_middle_json, run_mineru
from .normalise import normalise
from .pdf import PdfFile, without_heavy_drawings

#: Elements whose text the PDF does not confirm to this degree are reported for a look at the overlay.
LOW_TEXT_MATCH = 0.8

_COLOURS = {
    ElementKind.FIGURE: (0.85, 0.33, 0.1),
    ElementKind.TABLE: (0.1, 0.45, 0.8),
    ElementKind.HEADING: (0.5, 0.2, 0.6),
    ElementKind.FURNITURE: (0.6, 0.6, 0.6),
    ElementKind.REFERENCE: (0.6, 0.6, 0.6),
}


def file_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


class Ingestor:
    def __init__(
        self,
        settings: Settings,
        repository: Repository,
        chunking: ChunkSettings | None = None,
        similarity: NeighbourSimilarity | None = None,
        similarity_name: str = "",
        parse: Callable[[Path, Path], None] | None = None,
    ) -> None:
        self._settings = settings
        self._repository = repository
        self._chunking = chunking or ChunkSettings()
        self._similarity = similarity
        # Stored with the paper, because results can only be compared when the passages were cut in the same way.
        self._rule = f"semantic ({similarity_name or 'custom similarity'})" if similarity else "size"
        self._files = PaperFiles(settings.papers_dir)
        self._parse = parse or self._run_mineru

    def _run_mineru(self, pdf: Path, output: Path) -> None:
        s = self._settings
        light = output.with_name("without-heavy-drawings.pdf")
        try:
            source = light if without_heavy_drawings(pdf, light) else pdf
            run_mineru(s.mineru_command, source, output, s.mineru_tier, s.mineru_timeout_s)
        finally:
            light.unlink(missing_ok=True)

    def ingest(self, paper: CorpusPaper, source_pdf: Path, reparse: bool = False) -> tuple[ParsedDocument, list[Chunk]]:
        """Process one paper. The database changes only after every step has succeeded."""
        paper_id = paper.paper_id
        if file_sha256(source_pdf) != paper.pdf_sha256:
            raise ParserError(f"{paper_id}: the PDF is not the one in the frozen corpus (checksum differs)")
        original = self._files.pdf(paper_id)
        original.parent.mkdir(parents=True, exist_ok=True)
        if not original.exists() or file_sha256(original) != paper.pdf_sha256:
            shutil.copyfile(source_pdf, original)

        archive = self._files.parser_output(paper_id)
        if reparse or not archive.exists():
            self._parse(original, archive)
        middle = read_middle_json(archive)

        with PdfFile(original) as pdf:
            if len(middle["pages"]) != pdf.page_count:
                raise ParserError(f"{paper_id}: {len(middle['pages'])} pages parsed out of {pdf.page_count}")
            elements, warnings = normalise(paper_id, middle, pdf)
            images = original.parent / "images"
            shutil.rmtree(images, ignore_errors=True)
            for element in elements:
                if element.kind in (ElementKind.FIGURE, ElementKind.TABLE):
                    element.image_path = f"images/{element.element_id}.png"
                    pdf.crop(element.region.page, element.region.bbox, original.parent / element.image_path)
            pages = [pdf.page_info(number) for number in range(1, pdf.page_count + 1)]

        doubtful = [e.element_id for e in elements if e.text_match is not None and e.text_match < LOW_TEXT_MATCH]
        if doubtful:
            warnings.append(f"text differs from the PDF in {len(doubtful)} blocks: {', '.join(doubtful[:10])}")
        producer = middle["metadata"].get("producer", {})
        document = ParsedDocument(
            schema_version=SCHEMA_VERSION,
            paper_id=paper_id,
            title=paper.title,
            pdf_sha256=paper.pdf_sha256,
            parser=ParserInfo(
                name=producer.get("name", "mineru"),
                version=producer.get("version", "unknown"),
                options={"tier": self._settings.mineru_tier, "chunking": self._rule},
            ),
            parsed_at=utc_now(),
            pages=pages,
            elements=elements,
            warnings=warnings,
        )
        chunks = chunk_document(document, self._chunking, self._similarity)
        self._files.document(paper_id).write_text(document.model_dump_json(indent=1), encoding="utf-8", newline="\n")
        self._files.chunks(paper_id).write_text(
            "".join(f"{chunk.model_dump_json()}\n" for chunk in chunks), encoding="utf-8", newline="\n"
        )
        self._repository.save_paper(paper, document, chunks)
        return document, chunks

    def draw_overlays(self, document: ParsedDocument) -> Path:
        """Page images with the parsed blocks drawn on top, for checking a paper by eye."""
        directory = self._files.directory(document.paper_id) / "overlay"
        with PdfFile(self._files.pdf(document.paper_id)) as pdf:
            for info in document.pages:
                boxes = []
                for e in document.elements:
                    if e.region.page != info.page:
                        continue
                    name = e.label or e.kind.value
                    colour = _COLOURS.get(e.kind, (0.1, 0.6, 0.3))
                    boxes.append((e.region.bbox, f"{e.order} {name}", colour))
                    if e.caption_region:
                        boxes.append((e.caption_region.bbox, f"caption of {name}", colour))
                pdf.draw_boxes(info.page, boxes, directory / f"page-{info.page:03d}.png")
        return directory


def load_manifest(path: Path) -> CorpusManifest:
    return CorpusManifest.model_validate_json(path.read_text(encoding="utf-8"))


def index_version(chunks: list[Chunk], model: str) -> str:
    """Changes whenever the indexed text or the embedding model changes. Recorded with every experiment result."""
    digest = hashlib.sha256(model.encode())
    for chunk in sorted(chunks, key=lambda c: c.chunk_id):
        digest.update(canonical_json([chunk.chunk_id, chunk.text]).encode())
    return digest.hexdigest()[:16]


def describe(document: ParsedDocument, chunks: list[Chunk]) -> str:
    kinds = Counter(e.kind for e in document.elements)
    return (
        f"{document.paper_id}: {len(document.pages)} pages, {kinds[ElementKind.FIGURE]} figures, "
        f"{kinds[ElementKind.TABLE]} tables, {len(chunks)} chunks, {len(document.warnings)} notes"
    )
