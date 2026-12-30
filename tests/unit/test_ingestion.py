"""Ingestion on a small PDF drawn here, with MinerU's output written by hand. No model or download is needed."""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import pymupdf
import pytest

from mari.config import Settings
from mari.contracts.corpus import CorpusPaper
from mari.contracts.documents import ChunkKind, ElementKind
from mari.contracts.evidence import EvidenceRecord, quote_is_in
from mari.contracts.labels import caption_label
from mari.db.repository import Repository
from mari.graph.extract import worth_reading
from mari.ingestion.chunking import ChunkSettings, chunk_document, estimate_tokens, split_sentences
from mari.ingestion.jats import compare_with_xml
from mari.ingestion.mineru import ParserError, read_middle_json
from mari.ingestion.normalise import normalise
from mari.ingestion.pdf import PdfFile, without_heavy_drawings
from mari.ingestion.pipeline import Ingestor
from mari.ingestion.tables import parse_html_table, table_to_text

WIDTH, HEIGHT = 600, 800
BODY = (
    "The proposed model was trained on a large set of chest radiographs and evaluated on an external test set "
    "that was collected in a different hospital. It reached an F1 score of 0.81 for five findings. "
)


def text(value: str, box, kind: str = "text", **extra) -> dict:
    return {"type": kind, "bbox": list(box), "content": [{"type": "text", "content": value}], **extra}


def visual(kind: str, box, caption: str = "", body: str = "", caption_box=(0.1, 0.5, 0.9, 0.53)) -> dict:
    content = [{"type": f"{kind}_body", "bbox": list(box), "content": body}]
    if caption:
        content.append(text(caption, caption_box, f"{kind}_caption"))
    return {"type": kind, "bbox": list(box), "content": content}


def make_pdf(path: Path, pages: list[list[dict]]) -> None:
    """Print each block's text inside its box, so that the PDF and the parser output agree."""
    document = pymupdf.open()
    for blocks in pages:
        page = document.new_page(width=WIDTH, height=HEIGHT)
        for block in blocks:
            parts = block["content"] if block["type"] in ("image", "table") else [block]
            for part in parts:
                x0, y0, x1, y1 = part["bbox"]
                rect = pymupdf.Rect(x0 * WIDTH, y0 * HEIGHT, x1 * WIDTH, y1 * HEIGHT)
                value = part["content"] if isinstance(part["content"], str) else part["content"][0]["content"]
                if part["type"].endswith("_body") and not value:
                    page.draw_rect(rect, fill=(0.8, 0.8, 0.9))
                elif not value.startswith("<"):
                    page.insert_textbox(rect, value, fontsize=6)
    document.save(path)


def parse(tmp_path: Path, pages: list[list[dict]]):
    pdf = tmp_path / "paper.pdf"
    make_pdf(pdf, pages)
    middle = {"pages": [{"page_idx": n, "blocks": blocks} for n, blocks in enumerate(pages)]}
    with PdfFile(pdf) as opened:
        return normalise("PMC1", middle, opened)


def visuals(elements):
    return {e.label: e for e in elements if e.kind in (ElementKind.FIGURE, ElementKind.TABLE)}


def test_a_caption_left_as_text_is_joined_to_its_figure_and_leaves_the_body(tmp_path):
    elements, _ = parse(
        tmp_path,
        [
            [
                visual("image", (0.1, 0.1, 0.45, 0.4)),
                visual("image", (0.55, 0.1, 0.9, 0.4)),
                text("Fig. 2 | Overview of the two-stage model.", (0.1, 0.42, 0.9, 0.45)),
                text("Figure 2 shows that the model has two stages. " + BODY, (0.1, 0.55, 0.9, 0.65)),
            ]
        ],
    )
    figure = visuals(elements)["Figure 2"]
    assert figure.element_id == "PMC1-fig-2"
    assert figure.region.bbox.as_tuple() == pytest.approx((0.1, 0.1, 0.9, 0.4), abs=0.004), "both panels are its area"
    assert figure.caption.startswith("Fig. 2 | Overview")
    assert [e.text[:14] for e in elements if e.kind is ElementKind.PARAGRAPH] == ["Figure 2 shows"]


def drawn(tmp_path: Path, blocks: list[dict], draw) -> list:
    """Like ``parse`` for one page, with more printed on it than the parser's output says."""
    pdf = tmp_path / "drawn.pdf"
    make_pdf(pdf, [blocks])
    with pymupdf.open(pdf) as document:
        draw(document[0])
        document.save(tmp_path / "paper.pdf")
    with PdfFile(tmp_path / "paper.pdf") as opened:
        return normalise("PMC1", {"pages": [{"page_idx": 0, "blocks": blocks}]}, opened)[0]


def test_a_figure_cut_in_half_by_the_parser_gets_its_whole_area(tmp_path):
    whole = pymupdf.Rect(0.1 * WIDTH, 0.1 * HEIGHT, 0.9 * WIDTH, 0.4 * HEIGHT)
    blocks = [
        visual("image", (0.1, 0.25, 0.9, 0.4), "Figure 1. Overview of the model.", caption_box=(0.1, 0.42, 0.9, 0.45)),
        text(BODY * 3, (0.1, 0.5, 0.9, 0.7)),
    ]
    elements = drawn(tmp_path, blocks, lambda page: page.draw_rect(whole, fill=(0.2, 0.4, 0.8)))
    assert visuals(elements)["Figure 1"].region.bbox.as_tuple() == pytest.approx((0.1, 0.1, 0.9, 0.4), abs=0.01)


def test_panels_far_from_the_only_caption_belong_to_its_figure(tmp_path):
    blocks = [
        visual("image", (0.2, 0.08, 0.8, 0.4)),
        visual("image", (0.1, 0.48, 0.9, 0.85), "Figure 1. Two screens.", caption_box=(0.1, 0.87, 0.9, 0.9)),
    ]
    elements, _ = parse(tmp_path, [blocks])
    assert visuals(elements)["Figure 1"].region.bbox.y0 == pytest.approx(0.08, abs=0.01)


def test_a_drawing_to_the_left_of_its_caption_is_found_below_the_head_of_the_page(tmp_path):
    def draw(page):
        page.draw_rect(pymupdf.Rect(0.05 * WIDTH, 0.03 * HEIGHT, 0.3 * WIDTH, 0.1 * HEIGHT), fill=(0, 0, 1))  # a logo
        for n in range(4):
            x = (0.1 + n * 0.13) * WIDTH
            page.draw_rect(pymupdf.Rect(x, 0.15 * HEIGHT, x + 0.1 * WIDTH, 0.4 * HEIGHT), fill=(0.8, 0.3, 0.3))

    blocks = [
        text("Figure 1. Overview of the model and of its two encoders.", (0.66, 0.14, 0.92, 0.18)),
        text(BODY * 4, (0.1, 0.5, 0.49, 0.9)),
        text(BODY * 4, (0.52, 0.5, 0.92, 0.9)),
    ]
    box = visuals(drawn(tmp_path, blocks, draw))["Figure 1"].region.bbox
    assert box.as_tuple() == pytest.approx((0.1, 0.15, 0.59, 0.4), abs=0.02)


def test_a_table_that_swallowed_the_text_below_it_ends_at_its_last_line(tmp_path):
    def draw(page):
        for y in (0.15, 0.18, 0.3):
            page.draw_line((0.1 * WIDTH, y * HEIGHT), (0.9 * WIDTH, y * HEIGHT))
        for row, line in enumerate(("Model A 0.91", "Model B 0.87", "Model C 0.79")):
            page.insert_text((0.12 * WIDTH, (0.21 + row * 0.03) * HEIGHT), line, fontsize=7, fontname="cour")
        page.insert_textbox(pymupdf.Rect(60, 0.34 * HEIGHT, 540, 0.8 * HEIGHT), BODY * 6, fontsize=6)

    blocks = [
        visual("table", (0.1, 0.14, 0.9, 0.8), "Table 1. Accuracy of the models.", caption_box=(0.1, 0.1, 0.9, 0.13)),
        text(BODY * 5, (0.1, 0.82, 0.9, 0.93)),
    ]
    box = visuals(drawn(tmp_path, blocks, draw))["Table 1"].region.bbox
    assert 0.29 < box.y1 < 0.34


@pytest.mark.parametrize("value", ["Figure 4D shows the result", "Figure 2C), respectively, and the rest"])
def test_a_sentence_about_a_figure_is_not_a_caption(value):
    assert caption_label(value) is None


def test_a_line_of_body_text_taken_for_a_running_head_stays_in_the_body(tmp_path):
    line = "conclusion that the model reads chest radiographs as well as a specialist."
    blocks = [text(line, (0.1, 0.06, 0.9, 0.08), "header"), text(BODY * 4, (0.1, 0.1, 0.9, 0.3))]
    elements, _ = parse(tmp_path, [blocks])
    assert elements[0].kind is ElementKind.PARAGRAPH


def test_every_part_of_a_long_table_has_the_column_names(tmp_path):
    rows = "".join(f"<tr><td>Model {n} with a long name</td><td>0.{n}</td></tr>" for n in range(100, 220))
    html = f"<table><tr><th>Model</th><th>Macro F1</th></tr>{rows}</table>"
    elements, _ = parse(tmp_path, [[visual("table", (0.1, 0.1, 0.9, 0.45), "Table 1. Results.", html)]])
    parts = [c.text for c in chunk_document(_document(elements)) if c.kind is ChunkKind.TABLE_TEXT]
    assert len(parts) > 1
    assert all(part.startswith("Model | Macro F1\n") for part in parts)
    assert sum(part.count(" with a long name") for part in parts) == 120, "no row is lost or repeated"


def test_a_caption_in_two_columns_is_read_to_the_end(tmp_path):
    elements, _ = parse(
        tmp_path,
        [
            [
                visual("image", (0.1, 0.1, 0.9, 0.4)),
                text("Fig. 1 | Study design. a, The first part of", (0.1, 0.42, 0.48, 0.5)),
                text("the caption, which goes on in the second column.", (0.52, 0.42, 0.9, 0.5)),
            ]
        ],
    )
    figure = visuals(elements)["Figure 1"]
    assert figure.caption.endswith("first part of the caption, which goes on in the second column.")


def test_an_area_with_two_captions_becomes_two_figures(tmp_path):
    elements, _ = parse(
        tmp_path,
        [
            [
                visual("image", (0.1, 0.1, 0.9, 0.7)),
                text("Figure 1. The training loss.", (0.1, 0.36, 0.9, 0.39)),
                text("Figure 2. The validation loss.", (0.1, 0.72, 0.9, 0.75)),
            ]
        ],
    )
    first, second = (visuals(elements)[f"Figure {n}"].region.bbox for n in (1, 2))
    assert first.y1 < 0.37 < 0.38 < second.y0


def test_a_table_returned_as_loose_cells_is_rebuilt(tmp_path):
    cells = [
        text(value, (0.1 + 0.2 * c, 0.2 + 0.02 * r, 0.25 + 0.2 * c, 0.215 + 0.02 * r))
        for r, row in enumerate([["Model", "Accuracy"], ["Ours", "0.93"], ["Baseline", "0.87"]])
        for c, value in enumerate(row)
    ]
    elements, _ = parse(
        tmp_path,
        [[text("Table 3. Accuracy of both models.", (0.1, 0.16, 0.9, 0.19)), *cells, text(BODY, (0.1, 0.4, 0.9, 0.5))]],
    )
    table = visuals(elements)["Table 3"]
    assert "Ours | 0.93" in table.text
    assert not any(e.text == "0.93" for e in elements), "cells must not appear a second time as body text"


def test_a_full_page_figure_is_paired_with_the_caption_on_the_next_page(tmp_path):
    elements, _ = parse(
        tmp_path,
        [
            [visual("image", (0.1, 0.1, 0.9, 0.9))],
            [text("Fig. 4 | A figure on the page before.", (0.1, 0.05, 0.9, 0.08)), text(BODY, (0.1, 0.1, 0.9, 0.2))],
        ],
    )
    figure = visuals(elements)["Figure 4"]
    assert (figure.region.page, figure.caption_region.page) == (1, 2)


def test_logos_are_not_indexed_and_references_stand_apart(tmp_path):
    elements, _ = parse(
        tmp_path,
        [
            [
                visual("image", (0.8, 0.02, 0.9, 0.08)),
                text("Methods", (0.1, 0.1, 0.3, 0.12), "paragraph_title", level=2),
                text(BODY, (0.1, 0.15, 0.9, 0.25)),
                text("References", (0.1, 0.5, 0.3, 0.52), "paragraph_title", level=2),
                text("1. Smith J. A paper about chest X-rays. 2020.", (0.1, 0.55, 0.9, 0.6)),
                text("Med. Imaging (2024).", (0.1, 0.62, 0.9, 0.64), "paragraph_title", level=2),
            ]
        ],
    )
    assert [e.kind.value for e in elements] == [
        "furniture",
        "heading",
        "paragraph",
        "heading",
        "reference",
        "reference",
    ]
    assert elements[2].section_path == ["Methods"]
    body, references = chunk_document(_document(elements))
    assert body.section_path == ["Methods"]
    assert "Smith" not in body.text
    assert references.section_path == ["References"]
    assert "Smith" in references.text
    assert worth_reading(body)
    assert not worth_reading(references)


ENTRIES = [
    "11. Smith, J. et al. A first paper about chest X-rays. Nat. Med. 30, 11-20 (2020).",
    "12. Jones, K. & Brown, L. A second paper about reports. Radiology 31, 21-30 (2021).",
    "13. Miller, A. B. A third paper about retrieval. Preprint at arxiv.org/abs/2101.00001 (2021).",
    "14. Wang, Y. et al. A fourth paper about figures. Nat. Commun. 15, 654 (2024).",
]


def test_a_list_without_a_heading_is_recognised(tmp_path):
    page = [text("Discussion", (0.1, 0.05, 0.3, 0.07), "paragraph_title"), text(BODY, (0.1, 0.1, 0.9, 0.2))]
    page += [text(entry, (0.1, 0.3 + 0.05 * n, 0.9, 0.34 + 0.05 * n)) for n, entry in enumerate(ENTRIES)]
    elements, _ = parse(tmp_path, [page])
    assert [e.kind.value for e in elements] == ["heading", "paragraph", *["reference"] * 4]
    body, references = chunk_document(_document(elements))
    assert "Smith" not in body.text
    assert references.section_path == ["References"]


def test_methods_after_the_references_are_ordinary_text(tmp_path):
    page = [text("References", (0.1, 0.05, 0.3, 0.07), "paragraph_title")]
    page += [text(entry, (0.1, 0.1 + 0.05 * n, 0.9, 0.14 + 0.05 * n)) for n, entry in enumerate(ENTRIES)]
    page += [
        text("Publisher's note Springer Nature remains neutral.", (0.1, 0.4, 0.9, 0.42)),
        text("Methods", (0.1, 0.45, 0.3, 0.47)),
        text(BODY, (0.1, 0.5, 0.9, 0.6)),
    ]
    elements, _ = parse(tmp_path, [page])
    assert [e.kind.value for e in elements[-3:]] == ["paragraph", "heading", "paragraph"]
    assert elements[-1].section_path == ["Methods"]


def test_body_text_read_after_the_references_keeps_its_section(tmp_path):
    page = [
        text("Discussion", (0.1, 0.02, 0.3, 0.04), "paragraph_title"),
        text("References", (0.5, 0.05, 0.8, 0.07), "paragraph_title"),
        *(text(entry, (0.1, 0.1 + 0.05 * n, 0.9, 0.14 + 0.05 * n)) for n, entry in enumerate(ENTRIES)),
        text(BODY * 3, (0.1, 0.5, 0.9, 0.7)),
    ]
    elements, _ = parse(tmp_path, [page])
    assert elements[-1].kind is ElementKind.PARAGRAPH
    assert elements[-1].section_path == ["Discussion"]


def test_a_long_reference_list_is_cut_between_entries_only(tmp_path):
    entries = [
        f"{n}. Smith, J. et al. Paper number {n}. It has two sentences. Nat. Med. {n}, 11 (2020)." for n in range(1, 90)
    ]
    joined = " ".join(entries)  # as the parser returns a column that it ran together
    page = [
        text("References", (0.1, 0.02, 0.3, 0.04), "paragraph_title"),
        text(joined, (0.05, 0.05, 0.95, 0.95)),
    ]
    elements, _ = parse(tmp_path, [page])
    chunks = chunk_document(_document(elements))
    assert len(chunks) > 1
    for entry in entries:
        assert any(entry in chunk.text for chunk in chunks)


def test_text_the_pdf_does_not_contain_is_noticed(tmp_path):
    pdf = tmp_path / "paper.pdf"
    make_pdf(pdf, [[text(BODY, (0.1, 0.1, 0.9, 0.2))]])
    middle = {"pages": [{"page_idx": 0, "blocks": [text("Entirely different invented words", (0.1, 0.1, 0.9, 0.2))]}]}
    with PdfFile(pdf) as opened:
        (wrong,), _ = normalise("PMC1", middle, opened)
        (right,), _ = normalise(
            "PMC1", {"pages": [{"page_idx": 0, "blocks": [text(BODY, (0.1, 0.1, 0.9, 0.2))]}]}, opened
        )
    assert wrong.text_match < 0.3 and right.text_match == 1


def test_html_tables_with_spans():
    table = parse_html_table(
        "<table><tr><td rowspan=2>Model</td><td colspan=2>AUC</td></tr><tr><td>A</td><td>B</td></tr>"
        "<tr><td>Ours</td><td>0.9 &plusmn; 0.1</td><td>0.8</td></tr></table>"
    )
    assert (table.n_rows, table.n_cols) == (3, 3)
    assert {(c.row, c.col): c.text for c in table.cells}[(1, 1)] == "A"
    assert [c.text for c in table.cells if c.is_header] == ["Model", "AUC", "A", "B"]
    assert table_to_text(table).splitlines()[-1] == "Ours | 0.9 ± 0.1 | 0.8"
    assert parse_html_table("plain text") is None


def test_sentences_are_not_cut_at_abbreviations():
    value = "Smith et al. Reported this in Fig. 2. The result (see e.g. Table 1) held. It was 0.81."
    assert [value[a:b] for a, b in split_sentences(value)] == [
        "Smith et al. Reported this in Fig. 2.",
        "The result (see e.g. Table 1) held.",
        "It was 0.81.",
    ]


@pytest.mark.parametrize("semantic", [False, True])
def test_chunks_cover_the_text_and_every_span_is_an_exact_copy(tmp_path, semantic):
    blocks = [text(BODY * 6 + f"Paragraph {n} ends here.", (0.1, 0.1 + n * 0.2, 0.9, 0.28 + n * 0.2)) for n in range(4)]
    elements, _ = parse(tmp_path, [blocks])
    document = _document(elements)
    settings = ChunkSettings()
    similarity = (lambda sentences: [0.1 if "ends here" in s else 0.9 for s in sentences[:-1]]) if semantic else None
    chunks = chunk_document(document, settings, similarity)
    sources = {e.element_id: e.text for e in elements}
    for chunk in chunks:
        assert chunk.token_count <= settings.max_tokens
        for span in chunk.spans:
            assert chunk.text[span.start : span.end] in sources[span.element_id]
    covered = "".join("".join(c.text.split()) for c in chunks)
    assert covered == "".join("".join(e.text.split()) for e in elements)
    if semantic:
        assert all(c.text.endswith("ends here.") for c in chunks), "the cut falls where the topic changes"


def test_a_long_run_without_sentences_is_still_cut(tmp_path):
    elements, _ = parse(tmp_path, [[text("word " * 1500, (0.1, 0.1, 0.9, 0.9))]])
    chunks = chunk_document(_document(elements))
    assert max(c.token_count for c in chunks) <= 450
    assert sum(c.text.count("word") for c in chunks) == 1500


def test_token_estimate_is_in_a_sensible_range():
    assert 20 <= estimate_tokens(BODY) <= 60


def _document(elements):
    from mari.contracts.base import utc_now
    from mari.contracts.documents import PageInfo, ParsedDocument, ParserInfo

    pages = max(e.region.page for e in elements)
    return ParsedDocument(
        schema_version="1.0",
        paper_id="PMC1",
        title="t",
        pdf_sha256="0" * 64,
        parser=ParserInfo(name="mineru", version="test"),
        parsed_at=utc_now(),
        pages=[PageInfo(page=n + 1, width_pt=WIDTH, height_pt=HEIGHT, word_count=1) for n in range(pages)],
        elements=elements,
    )


# --- The whole pipeline ---

PAGES = [
    [text("Results", (0.1, 0.05, 0.3, 0.07), "paragraph_title", level=2), text(BODY, (0.1, 0.1, 0.9, 0.2))],
    [
        visual(
            "table",
            (0.1, 0.55, 0.9, 0.7),
            "Table 1. Results of the comparison.",
            "<table><tr><td>Ours</td><td>0.93</td></tr></table>",
        ),
    ],
]
XML = f"""<article><body><sec><title>Results</title><p>{BODY}</p>
<table-wrap><label>Table 1</label><caption><p>Results of the comparison.</p></caption></table-wrap>
<table-wrap><label>Table 2</label><caption><p>Missing.</p></caption></table-wrap></sec></body></article>"""


@pytest.fixture
def ingested(tmp_path):
    source = tmp_path / "source.pdf"
    make_pdf(source, PAGES)
    paper = CorpusPaper(
        paper_id="PMC1",
        title="Test",
        license="CC BY",
        pdf_url="https://example.org",
        pdf_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
    )
    settings = Settings(_env_file=None, data_dir=tmp_path / "data")
    repository = Repository.from_url(f"sqlite:///{(tmp_path / 'db.sqlite').as_posix()}")
    repository.create_schema()
    calls = []

    def fake_mineru(pdf: Path, output: Path) -> None:
        calls.append(pdf)
        middle = {
            "metadata": {"producer": {"name": "mineru", "version": "4.5.2"}},
            "pages": [{"page_idx": n, "blocks": blocks} for n, blocks in enumerate(PAGES)],
        }
        with zipfile.ZipFile(output, "w") as bundle:
            bundle.writestr("middle_json.json", json.dumps(middle))

    return Ingestor(settings, repository, parse=fake_mineru), paper, source, repository, settings, calls


def test_every_citation_can_be_followed_back_to_the_pdf(ingested):
    ingestor, paper, source, repository, settings, _ = ingested
    ingestor.ingest(paper, source)
    with PdfFile(settings.papers_dir / "PMC1" / "original.pdf") as pdf:
        for chunk in repository.chunks("PMC1"):
            if chunk.kind is ChunkKind.TABLE_TEXT:
                continue  # drawn without its text in this test
            record = EvidenceRecord.from_chunk(chunk)
            region = record.locator.regions[0]
            assert quote_is_in(record.quote, pdf.text_in(region.page, region.bbox))
    table = repository.element("PMC1-tab-1")
    assert table.table.is_structured
    assert (settings.papers_dir / "PMC1" / table.image_path).is_file()


def test_running_again_reuses_the_parse_and_gives_the_same_chunks(ingested):
    ingestor, paper, source, repository, _, calls = ingested
    _, first = ingestor.ingest(paper, source)
    _, second = ingestor.ingest(paper, source)
    assert first == second == repository.chunks("PMC1")
    assert len(calls) == 1


def test_a_changed_pdf_is_refused(ingested, tmp_path):
    ingestor, paper, source, repository, *_ = ingested
    source.write_bytes(source.read_bytes() + b"\n")
    with pytest.raises(ParserError, match="checksum differs"):
        ingestor.ingest(paper, source)
    assert repository.paper_ids() == []


def test_quality_report_names_what_is_missing(ingested, tmp_path):
    ingestor, paper, source, *_ = ingested
    document, chunks = ingestor.ingest(paper, source)
    xml = tmp_path / "paper.xml"
    xml.write_text(XML, encoding="utf-8")
    result = compare_with_xml(document, chunks, xml)
    assert (result.tables_found, result.tables_expected, result.missing) == (1, 2, ["table 2"])
    assert (result.paragraphs_found, result.paragraphs_expected) == (1, 1)


def test_a_broken_archive_is_reported(tmp_path):
    (tmp_path / "x.zip").write_bytes(b"not a zip")
    with pytest.raises(ParserError, match="not a MinerU result"):
        read_middle_json(tmp_path / "x.zip")


def test_heavy_drawings_are_left_out_for_the_parser_but_the_text_stays(tmp_path):
    source, light = tmp_path / "a.pdf", tmp_path / "light.pdf"
    with pymupdf.open() as document:
        for lines in (2, 3000):
            page = document.new_page()
            page.insert_text((72, 72), "Accuracy rose to 91.2%")
            shape = page.new_shape()
            for n in range(lines):
                shape.draw_line((100 + n % 300, 200), (110 + n % 300, 400))
            shape.finish()
            shape.commit()
        document.save(source)
    assert without_heavy_drawings(source, light, limit=20_000) == [2]
    with pymupdf.open(light) as document:
        assert [len(page.get_drawings()) > 0 for page in document] == [True, False]
        assert "91.2%" in document[1].get_text()
    assert without_heavy_drawings(source, tmp_path / "none.pdf", limit=10**9) == []
    assert not (tmp_path / "none.pdf").exists()


def test_a_title_page_taken_for_a_table_becomes_paragraphs(tmp_path):
    left = "Received 17 August 2023"
    right = "We trained a model on one million echocardiogram videos and report its accuracy."
    page = [
        text(left, (0.05, 0.3, 0.3, 0.32)),
        text(right, (0.4, 0.35, 0.95, 0.38)),
    ]
    make_pdf(tmp_path / "p.pdf", [page])
    false_table = visual("table", (0.04, 0.28, 0.96, 0.4), body=f"{left} {right}")
    with PdfFile(tmp_path / "p.pdf") as pdf:
        elements, _ = normalise("PMC1", {"pages": [{"page_idx": 0, "blocks": [false_table]}]}, pdf)
    assert not visuals(elements)
    assert any(right.split()[-1] in e.text and "Received" not in e.text for e in elements)


def test_a_distant_panel_joins_the_figure_it_touches(tmp_path):
    page = [
        visual("image", (0.1, 0.05, 0.9, 0.3)),
        visual("image", (0.1, 0.31, 0.9, 0.7), "Figure 1. Two panels.", caption_box=(0.1, 0.72, 0.9, 0.74)),
    ]
    elements, _ = parse(tmp_path, [page])
    ((label, figure),) = visuals(elements).items()
    assert label == "Figure 1"
    assert figure.region.bbox.y0 < 0.06
