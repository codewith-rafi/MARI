"""Build the interface's sample data: invented papers, answers and numbers, all marked as samples.

Run from the repository root:  uv run python frontend/sample/build_samples.py

Everything is built through ``mari.contracts``, so sample data that breaks a contract cannot be written.
The output is only served by ``npm run sample``. It is never part of a production build.
"""

# ruff: noqa: E501 (the sample text is easier to read on one line)

from __future__ import annotations

import json
import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pymupdf

from mari.contracts import agents, api, evidence, graph, report, trace
from mari.contracts.base import BBox
from mari.contracts.documents import (
    Chunk,
    ChunkKind,
    ChunkSpan,
    DocumentElement,
    ElementKind,
    PageInfo,
    PageRegion,
    TableCell,
    TableData,
)
from mari.contracts.trace import AgentRole

HERE = Path(__file__).parent
PUBLIC = HERE / "public" / "sample"
W, H = 595.0, 790.0
MARGIN = 62.0
INK, GREY, BLUE = (0.1, 0.12, 0.15), (0.45, 0.48, 0.52), (0.16, 0.4, 0.6)
T0 = datetime(2026, 1, 1, 9, 0, tzinfo=UTC)


class Paper:
    """Lays out one invented PDF and records where every element went."""

    def __init__(self, paper_id: str, title: str, year: int, first_page_label: int) -> None:
        self.id, self.title, self.year, self.first_label = paper_id, title, year, first_page_label
        self.pdf = pymupdf.open()
        self.elements: list[DocumentElement] = []
        self.section: list[str] = []
        self.blocks = 0
        self.new_page()
        self.text(ElementKind.TITLE, title, 17, "tibo")
        self.text(ElementKind.PARAGRAPH, "Sample Author One, Sample Author Two", 9.5, "tiit")

    # --- layout ---

    def new_page(self) -> None:
        self.page = self.pdf.new_page(width=W, height=H)
        self.y, self.blocks = 74.0, 0
        self.page.insert_text(
            (MARGIN, 40),
            "SAMPLE DOCUMENT. Invented text, not a real paper.",
            fontsize=9,
            fontname="hebo",
            color=(0.7, 0.2, 0),
        )
        centre = pymupdf.Point(W / 2, H / 2)
        self.page.insert_text(
            (W / 2 - 180, H / 2 + 30),
            "SAMPLE",
            fontsize=96,
            fontname="hebo",
            color=(0.95, 0.88, 0.8),
            overlay=False,
            morph=(centre, pymupdf.Matrix(1, 1).prerotate(35)),
        )
        self.page.insert_text((W / 2 - 8, H - 32), str(self.label), fontsize=9, fontname="tiro", color=GREY)

    @property
    def number(self) -> int:
        return self.page.number + 1

    @property
    def label(self) -> str:
        return str(self.first_label + self.page.number)

    def region(self, rect: pymupdf.Rect) -> PageRegion:
        r = [round(v, 4) for v in (rect.x0 / W, rect.y0 / H, rect.x1 / W, rect.y1 / H)]
        return PageRegion(page=self.number, page_label=self.label, bbox=BBox(x0=r[0], y0=r[1], x1=r[2], y1=r[3]))

    def put(self, text: str, size: float, font: str) -> pymupdf.Rect:
        for _ in range(2):
            box = pymupdf.Rect(MARGIN, self.y, W - MARGIN, H - 60)
            left = self.page.insert_textbox(box, text, fontsize=size, fontname=font, color=INK, lineheight=1.35)
            if left >= 0:
                used = pymupdf.Rect(box.x0 - 3, box.y0 - 1, box.x1 + 3, box.y1 - left + 3)
                self.y = used.y1 + 9
                return used
            self.new_page()
        raise ValueError("text does not fit on a page")

    def add(self, kind: ElementKind, region: PageRegion, element_id: str | None = None, **extra) -> DocumentElement:
        element = DocumentElement(
            element_id=element_id or f"{self.id}-p{self.number:03d}-b{self.blocks:03d}",
            paper_id=self.id,
            kind=kind,
            order=len(self.elements),
            region=region,
            section_path=list(self.section),
            text_match=1.0,
            **extra,
        )
        self.blocks += 1
        self.elements.append(element)
        return element

    def text(self, kind: ElementKind, text: str, size: float = 10.5, font: str = "tiro") -> DocumentElement:
        rect = self.put(text, size, font)
        return self.add(kind, self.region(rect), text=text)

    def heading(self, text: str) -> None:
        self.section = [text]
        self.text(ElementKind.HEADING, text, 12.5, "tibo")

    def para(self, text: str) -> DocumentElement:
        return self.text(ElementKind.PARAGRAPH, text)

    def visual(self, kind: ElementKind, number: int, caption: str, height: float, draw, **extra) -> DocumentElement:
        if self.y + height + 40 > H - 60:
            self.new_page()
        box = pymupdf.Rect(MARGIN, self.y, W - MARGIN, self.y + height)
        draw(self.page, box)
        self.y = box.y1 + 6
        region = self.region(box)
        caption_region = self.region(self.put(caption, 9, "tiit"))
        name = "fig" if kind is ElementKind.FIGURE else "tab"
        element_id = f"{self.id}-{name}-{number}"
        pixmap = self.page.get_pixmap(clip=box, dpi=150)
        pixmap.save(PUBLIC / f"{element_id}.png")
        return self.add(
            kind,
            region,
            element_id,
            label=f"{'Figure' if name == 'fig' else 'Table'} {number}",
            caption=caption,
            caption_region=caption_region,
            image_path=f"images/{element_id}.png",
            **extra,
        )

    def table(self, number: int, caption: str, rows: list[list[str]]) -> DocumentElement:
        def draw(page, box):
            width, line = box.width / len(rows[0]), box.height / len(rows)
            for r, row in enumerate(rows):
                y = box.y0 + r * line
                if r < 2:
                    page.draw_line((box.x0, y), (box.x1, y), color=INK, width=0.8)
                for c, value in enumerate(row):
                    page.insert_text(
                        (box.x0 + c * width + 4, y + 14),
                        value,
                        fontsize=9.5,
                        fontname="tibo" if r == 0 else "tiro",
                        color=INK,
                    )
            page.draw_line((box.x0, box.y1), (box.x1, box.y1), color=INK, width=0.8)

        cells = [
            TableCell(row=r, col=c, text=v, is_header=r == 0) for r, row in enumerate(rows) for c, v in enumerate(row)
        ]
        return self.visual(
            ElementKind.TABLE,
            number,
            caption,
            20.0 * len(rows),
            draw,
            text="\n".join(" | ".join(row) for row in rows),
            table=TableData(n_rows=len(rows), n_cols=len(rows[0]), cells=cells),
        )

    # --- output ---

    def pages(self) -> list[PageInfo]:
        return [
            PageInfo(
                page=i + 1,
                page_label=str(self.first_label + i),
                width_pt=W,
                height_pt=H,
                word_count=len(p.get_text("words")),
            )
            for i, p in enumerate(self.pdf)
        ]

    def detail(self) -> api.PaperDetail:
        visuals = [e for e in self.elements if e.kind in (ElementKind.FIGURE, ElementKind.TABLE)]
        return api.PaperDetail(
            paper_id=self.id,
            title=self.title,
            authors=["Sample Author One", "Sample Author Two"],
            year=self.year,
            journal="Journal of Invented Samples",
            license="Sample",
            pages=len(self.pdf),
            figures=sum(e.kind == "figure" for e in visuals),
            tables=sum(e.kind == "table" for e in visuals),
            page_info=self.pages(),
            visuals=visuals,
        )


def architecture(labels: list[str]):
    def draw(page, box):
        gap = 22
        width = (box.width - gap * (len(labels) - 1)) / len(labels)
        for i, label in enumerate(labels):
            x = box.x0 + i * (width + gap)
            rect = pymupdf.Rect(x, box.y0 + 28, x + width, box.y1 - 28)
            page.draw_rect(rect, color=BLUE, fill=(0.91, 0.95, 0.98), width=1)
            page.insert_textbox(
                pymupdf.Rect(rect.x0 + 4, rect.y0 + rect.height / 2 - 14, rect.x1 - 4, rect.y1),
                label,
                fontsize=9.5,
                fontname="helv",
                align=1,
            )
            if i:
                y = (rect.y0 + rect.y1) / 2
                page.draw_line((x - gap + 2, y), (x - 3, y), color=INK, width=1.2)
                page.draw_line((x - 8, y - 4), (x - 3, y), color=INK, width=1.2)
                page.draw_line((x - 8, y + 4), (x - 3, y), color=INK, width=1.2)

    return draw


def bars(values: dict[str, float], top: float):
    def draw(page, box):
        base, height = box.y1 - 24, box.height - 48
        page.draw_line((box.x0 + 30, base), (box.x1 - 20, base), color=INK, width=0.8)
        slot = (box.width - 60) / len(values)
        for i, (name, value) in enumerate(values.items()):
            x = box.x0 + 30 + i * slot + slot * 0.25
            page.draw_rect(pymupdf.Rect(x, base - height * value / top, x + slot * 0.5, base), color=None, fill=BLUE)
            page.insert_text((x, base + 14), name, fontsize=9, fontname="helv", color=INK)

    return draw


def cite(element: DocumentElement, quote: str | None = None) -> evidence.EvidenceRecord:
    """Evidence for one sentence of a paragraph, built the way the retriever builds it."""
    text = element.text
    chunk = Chunk(
        chunk_id=f"{element.paper_id}-c{element.order:04d}",
        paper_id=element.paper_id,
        kind=ChunkKind.TEXT,
        order=element.order,
        text=text,
        section_path=element.section_path,
        token_count=len(text.split()),
        spans=[ChunkSpan(start=0, end=len(text), element_id=element.element_id, region=element.region)],
    )
    start = text.index(quote) if quote else 0
    return evidence.EvidenceRecord.from_chunk(chunk, start, start + len(quote or text))


def build() -> dict:
    # --- three invented papers ---
    a = Paper("SAMPLEA", "Sample paper A: SampleNet-A, an invented model that writes chest X-ray reports", 2025, 101)
    a.heading("Abstract")
    a.para(
        "This document was written to test a user interface. The model, the dataset and every number in it are invented, and nothing here describes real research."
    )
    a.heading("1 Methods")
    a_arch = a.para(
        "SampleNet-A joins a vision transformer to a language decoder through a small projection layer. The image encoder is frozen, and only the projection layer and the decoder are trained."
    )
    a_data = a.para(
        "The model was trained on Placeholder-CXR, an invented collection of 12,345 image and report pairs. Studies from the same patient were kept in the same split."
    )
    a_fig = a.visual(
        ElementKind.FIGURE,
        1,
        "Figure 1. Overview of SampleNet-A. The projection layer links the frozen image encoder to the decoder.",
        130,
        architecture(["Chest X-ray", "Image encoder (frozen)", "Projection layer", "Language decoder", "Report"]),
    )
    a.para(
        "Training ran for ten epochs on one graphics card. The learning rate was chosen on the validation split, and the test split was opened once, after all choices had been made."
    )
    a.para(
        "Reports were lower-cased and shortened to 256 tokens. Images were resized to 384 by 384 pixels without cropping, so that the edges of the lungs stayed visible."
    )
    a.heading("2 Results")
    a_res = a.para(
        "On the Placeholder-CXR test split, SampleNet-A reached an F1 score of 0.50 and a BLEU-4 score of 0.10. Table 1 lists the results for each split."
    )
    a_tab = a.table(
        1,
        "Table 1. Invented results of SampleNet-A on the two Placeholder-CXR splits.",
        [
            ["Split", "Studies", "F1", "BLEU-4"],
            ["Validation", "1,000", "0.52", "0.11"],
            ["Test", "2,000", "0.50", "0.10"],
        ],
    )
    a.heading("3 Limitations")
    a_lim = a.para(
        "All images came from a single invented hospital, so the results may not hold elsewhere. We did not compare the generated reports with reports written by radiologists."
    )

    b = Paper("SAMPLEB", "Sample paper B: SampleNet-B and retrieval of similar invented cases", 2026, 1)
    b.heading("Abstract")
    b.para(
        "This document was written to test a user interface. The model, the dataset and every number in it are invented, and nothing here describes real research."
    )
    b.heading("1 Methods")
    b_arch = b.para(
        "SampleNet-B first retrieves five similar cases and then writes a report with those cases in its context. The encoder and the decoder are trained together."
    )
    b_data = b.para(
        "We trained SampleNet-B on Placeholder-CXR and on Example-Reports, a second invented collection with 6,789 studies."
    )
    b.para(
        "The index was rebuilt after each epoch. Cases from the patient being reported were removed from the results before they reached the decoder."
    )
    b.heading("2 Results")
    b_res = b.para(
        "SampleNet-B obtained an F1 score of 0.60 on the Placeholder-CXR test split. Without retrieval the score fell to 0.55."
    )
    b_fig = b.visual(
        ElementKind.FIGURE,
        2,
        "Figure 2. Invented F1 scores on Placeholder-CXR with and without retrieval.",
        170,
        bars({"No retrieval": 0.55, "1 case": 0.57, "5 cases": 0.60}, 0.7),
    )
    b.heading("3 Limitations")
    b_lim = b.para("Retrieval added 1.5 seconds to each report. External validation was not performed.")

    c = Paper("SAMPLEC", "Sample paper C: an invented survey of evaluation practice", 2024, 55)
    c.heading("1 Findings")
    c_find = c.para(
        "Of the ten invented systems reviewed, two were tested on images from a hospital that had not supplied training data."
    )
    c.para(
        "The remaining systems reported results on a held-out part of their own training collection. This document is a sample for testing an interface."
    )
    papers = {p.id: p for p in (a, b, c)}

    # --- evidence ---
    vlm = "sample-vlm"
    reading = evidence.VisualReading
    ev = {
        "a_arch": cite(a_arch),
        "a_data": cite(
            a_data, "The model was trained on Placeholder-CXR, an invented collection of 12,345 image and report pairs."
        ),
        "a_res": cite(
            a_res,
            "On the Placeholder-CXR test split, SampleNet-A reached an F1 score of 0.50 and a BLEU-4 score of 0.10.",
        ),
        "a_lim": cite(a_lim, "All images came from a single invented hospital, so the results may not hold elsewhere."),
        "a_tab": evidence.EvidenceRecord.from_visual(a_tab),
        "a_fig": evidence.EvidenceRecord.from_visual(
            a_fig,
            evidence.VisualInterpretation(
                element_id=a_fig.element_id,
                model=vlm,
                prompt_sha="0" * 12,
                question="How do the parts connect?",
                description="Five boxes joined left to right by arrows: chest X-ray, frozen image encoder, projection layer, language decoder, report.",
                readings=[
                    reading(
                        name="Component 3",
                        value="Projection layer",
                        check="matched",
                        matched_element_id=a_arch.element_id,
                    )
                ],
            ),
        ),
        "b_arch": cite(
            b_arch,
            "SampleNet-B first retrieves five similar cases and then writes a report with those cases in its context.",
        ),
        "b_data": cite(b_data),
        "b_res": cite(b_res, "SampleNet-B obtained an F1 score of 0.60 on the Placeholder-CXR test split."),
        "b_lim": cite(b_lim, "External validation was not performed."),
        "b_fig": evidence.EvidenceRecord.from_visual(
            b_fig,
            evidence.VisualInterpretation(
                element_id=b_fig.element_id,
                model=vlm,
                prompt_sha="0" * 12,
                question="What F1 score does each bar show?",
                description="Three bars that rise from left to right: no retrieval, one case, five cases.",
                readings=[
                    reading(name="No retrieval", value="0.55", check="matched", matched_element_id=b_res.element_id),
                    reading(name="1 case", value="0.57", check="printed"),
                    reading(name="5 cases", value="0.62", check="mismatched", matched_element_id=b_res.element_id),
                ],
            ),
        ),
        "c_find": cite(c_find),
    }

    # --- the finished answer ---
    K, L, C = report.ClaimKind, report.VerdictLabel, report.VerificationCheck
    claims: list[report.Claim] = []
    verdicts: list[report.ClaimVerdict] = []

    def claim(
        kind,
        text,
        sources,
        label=L.SUPPORTED,
        why="The cited passage states this directly.",
        failed=None,
        detail=None,
        fix=None,
        unconfirmed=False,
    ) -> str:
        claim_id = f"cl-{len(claims) + 1:03d}"
        claims.append(
            report.Claim(
                claim_id=claim_id,
                kind=kind,
                text=text,
                evidence_ids=[ev[s].evidence_id for s in sources],
                unconfirmed_reading=unconfirmed,
            )
        )
        # A partial verdict without a failed check means that the check could not be made.
        missing = C.ENTAILMENT if label == L.PARTIAL and failed is None else None
        checks = [
            report.CheckResult(
                check=check,
                passed=None if check == missing else check != failed,
                detail=detail if check == failed else None,
            )
            for check in C
        ]
        verdicts.append(
            report.ClaimVerdict(claim_id=claim_id, label=label, checks=checks, rationale=why, suggested_fix=fix)
        )
        return claim_id

    c1 = claim(
        K.FACT,
        "SampleNet-A connects a frozen vision transformer to a language decoder through a projection layer.",
        ["a_arch", "a_fig"],
    )
    c2 = claim(K.FACT, "SampleNet-B retrieves five similar cases before it writes a report.", ["b_arch"])
    c3 = claim(
        K.FACT, "SampleNet-A was trained on Placeholder-CXR, which holds 12,345 image and report pairs.", ["a_data"]
    )
    c4 = claim(K.FACT, "SampleNet-B was trained on Placeholder-CXR and Example-Reports.", ["b_data"])
    c5 = claim(
        K.NUMBER, "SampleNet-A reached an F1 score of 0.50 on the Placeholder-CXR test split.", ["a_res", "a_tab"]
    )
    c6 = claim(K.NUMBER, "SampleNet-B reached an F1 score of 0.60 on the same split.", ["b_res"])
    c7 = claim(
        K.COMPARISON,
        "SampleNet-B scored higher than SampleNet-A because it retrieves similar cases.",
        ["a_res", "b_res"],
        L.PARTIAL,
        "The scores support the ranking. The passages do not compare the two models, so the cause is not shown.",
        C.ENTAILMENT,
        "The cause is not stated in either passage.",
        "SampleNet-B reported a higher F1 score than SampleNet-A on the same split.",
    )
    c8 = claim(
        K.VISUAL,
        "In the bar chart, the F1 score rises as more cases are retrieved, to 0.62 with five cases.",
        ["b_fig"],
        L.CONTRADICTED,
        "The chart was read as 0.62, but the text of the paper gives 0.60.",
        C.NUMBERS_IN_EVIDENCE,
        "0.62 is not in the printed text; the paper states 0.60.",
    )
    c9 = claim(K.LIMITATION, "SampleNet-A was developed on images from a single hospital.", ["a_lim"])
    c10 = claim(K.LIMITATION, "SampleNet-B was not validated on outside data.", ["b_lim"])
    c11 = claim(
        K.GAP,
        "Neither model appears to have been tested at a hospital that did not supply training data, and testing at outside hospitals may be uncommon in this field.",
        ["a_lim", "b_lim", "c_find"],
    )

    c12 = claim(
        K.VISUAL,
        "With one retrieved case, SampleNet-B reached an F1 score of 0.57.",
        ["b_fig"],
        why="The reading of the chart states this value.",
        unconfirmed=True,
    )
    c13 = claim(
        K.LIMITATION,
        "Retrieval made SampleNet-B slower by 1.5 seconds for each report.",
        ["b_lim"],
        L.PARTIAL,
        "The source exists, but it was not checked whether it supports this statement.",
    )

    cell, state = report.ComparisonCell, report.CellState
    table = report.ComparisonTable(
        title="Models compared",
        columns=["Architecture", "Training data", "Test F1", "F1, one case", "Speed", "Limitation"],
        rows=[
            report.ComparisonRow(
                subject="SampleNet-A",
                paper_id=a.id,
                cells=[
                    cell(text="Frozen encoder, projection layer, decoder", claim_id=c1),
                    cell(text="Placeholder-CXR", claim_id=c3),
                    cell(text="0.50", claim_id=c5),
                    cell(text="", state=state.NOT_REPORTED),
                    cell(text="not reported"),
                    cell(text="One hospital", claim_id=c9),
                ],
            ),
            report.ComparisonRow(
                subject="SampleNet-B",
                paper_id=b.id,
                cells=[
                    cell(text="Retrieval, then decoder", claim_id=c2),
                    cell(text="Placeholder-CXR, Example-Reports", claim_id=c4),
                    cell(text="0.60", claim_id=c6),
                    cell(text="0.57", claim_id=c12),
                    cell(text="", state=state.NOT_SUPPORTED),
                    cell(text="No external validation", claim_id=c10),
                ],
            ),
        ],
    )
    section = report.ReportSection
    question = "Compare the sample models for chest X-ray reporting. What are their architectures, training data, results and limitations?"
    answer = report.ResearchReport(
        question=question,
        status="answered",
        claims=claims,
        verdicts=verdicts,
        evidence=list(ev.values()),
        tables=[table],
        sections=[
            section(heading="Architectures", claim_ids=[c1, c2]),
            section(heading="Training data", claim_ids=[c3, c4]),
            section(heading="Reported results", claim_ids=[c5, c6, c7, c12]),
            section(heading="Limitations", claim_ids=[c9, c10, c13]),
            section(heading="Possible research gaps", claim_ids=[c11]),
        ],
        visuals=[
            report.VisualExplanation(element_id=a_fig.element_id, claim_ids=[c1]),
            report.VisualExplanation(element_id=b_fig.element_id, claim_ids=[c8]),
        ],
        left_out=1,
        notes=["Sample note: one part of the question was not searched, because the limit of searches was reached."],
        confidence=round(sum(v.label == L.SUPPORTED for v in verdicts) / len(verdicts), 3),
    )
    abstained = report.ResearchReport(
        question="Which sample model works best on paediatric images?",
        status="abstained",
        abstention_reason="None of the papers reports results for children. The three sample papers do not mention paediatric images.",
    )
    baseline = report.ResearchReport(
        question=question,
        status="answered",
        claims=[
            report.Claim(
                claim_id="cl-001",
                kind=K.FACT,
                text="Sample models usually combine an image encoder with a language decoder.",
                evidence_ids=[],
            ),
            report.Claim(
                claim_id="cl-002",
                kind=K.LIMITATION,
                text="Many sample models are tested on data from a small number of hospitals.",
                evidence_ids=[],
            ),
        ],
        sections=[section(heading="Answer", claim_ids=["cl-001", "cl-002"])],
    )

    # --- how the answer was produced ---
    need = agents.EvidenceNeed
    plan = agents.ResearchPlan(
        question=question,
        comparison_columns=table.columns,
        rationale="The question asks for four properties of each model. Results need tables, and the architectures are drawn in figures.",
        sub_questions=[
            agents.SubQuestion(
                sub_question_id="sq-01",
                text="Which architecture does each model use?",
                needs=[need.TEXT, need.FIGURE],
                search_queries=["model architecture encoder decoder"],
                entity_names=["SampleNet-A", "SampleNet-B"],
            ),
            agents.SubQuestion(
                sub_question_id="sq-02",
                text="Which datasets were used for training?",
                needs=[need.TEXT, need.GRAPH],
                search_queries=["trained on dataset"],
                entity_names=["Placeholder-CXR"],
            ),
            agents.SubQuestion(
                sub_question_id="sq-03",
                text="What results and limitations are reported?",
                needs=[need.TEXT, need.TABLE],
                search_queries=["F1 score test split", "limitations external validation"],
                depends_on=["sq-02"],
            ),
        ],
    )
    R = AgentRole
    script: list[dict] = []
    clock = [T0]
    tool_calls: list[trace.ToolCallRecord] = []
    usage: list[trace.LLMUsage] = []

    def emit(cls, seconds: float = 1.2, **fields) -> None:
        clock[0] += timedelta(seconds=seconds)
        script.append(cls(seq=len(script) + 1, run_id="sample-run", at=clock[0], **fields).model_dump(mode="json"))

    def step(role, node, state="started", sq=None, message="", seconds=1.2):
        emit(api.StepEvent, seconds, role=role, node=node, state=state, sub_question_id=sq, message=message)

    def tool(role, name, arguments, ms, ok=True, code=None, attempts=1):
        call = trace.ToolCallRecord(
            call_id=f"tc-{len(tool_calls) + 1}",
            role=role,
            tool=name,
            arguments=arguments,
            ok=ok,
            error_code=code,
            attempts=attempts,
            latency_ms=ms,
            started_at=clock[0],
        )
        tool_calls.append(call)
        emit(api.ToolEvent, 0.6, call=call)

    def model(role, prompt, tokens_in, tokens_out, ms, images=0):
        usage.append(
            trace.LLMUsage(
                call_id=f"lc-{len(usage) + 1}",
                role=role,
                requested_model="sample-llm",
                served_model="sample-llm",
                prompt_name=prompt,
                prompt_sha="0" * 12,
                input_tokens=tokens_in,
                output_tokens=tokens_out,
                images=images,
                latency_ms=ms,
                cost_usd=0.001,
                started_at=clock[0],
            )
        )

    emit(api.StatusEvent, 0.2, status="running")
    step(R.PLANNER, "plan", seconds=0.3)
    model(R.PLANNER, "planner", 1000, 300, 2000)
    emit(api.PlanEvent, 1.6, plan=plan)
    step(R.PLANNER, "plan", "finished", message="Split the question into 3 parts")
    for sq in ("sq-01", "sq-02"):
        step(R.EVIDENCE, "gather_evidence", sq=sq, seconds=0.2)
    tool(R.EVIDENCE, "search_passages", {"query": "model architecture encoder decoder", "top_k": 10}, 210)
    tool(R.EVIDENCE, "resolve_entity", {"name": "Placeholder-CXR"}, 40)
    tool(
        R.EVIDENCE,
        "query_graph",
        {"kind": "models_on_dataset", "entity_ids": ["dataset:placeholder-cxr"]},
        45000,
        False,
        "timeout",
    )
    step(R.EVIDENCE, "gather_evidence", "retrying", "sq-02", "The graph query timed out")
    tool(
        R.EVIDENCE,
        "query_graph",
        {"kind": "models_on_dataset", "entity_ids": ["dataset:placeholder-cxr"]},
        95,
        attempts=2,
    )
    step(R.EVIDENCE, "gather_evidence", "finished", "sq-01", "Found 4 passages and 1 figure")
    step(R.MULTIMODAL, "read_visuals", sq="sq-01", seconds=0.3)
    tool(R.MULTIMODAL, "get_visual", {"element_id": a_fig.element_id}, 60)
    model(R.MULTIMODAL, "figure", 1500, 200, 3100, 1)
    step(R.MULTIMODAL, "read_visuals", "finished", "sq-01", "Read 1 figure")
    step(R.EVIDENCE, "gather_evidence", "finished", "sq-02", "Found 3 passages and 2 graph links")
    step(R.EVIDENCE, "gather_evidence", sq="sq-03", seconds=0.2)
    tool(R.EVIDENCE, "search_passages", {"query": "F1 score test split", "top_k": 10}, 190)
    tool(R.EVIDENCE, "search_passages", {"query": "limitations external validation", "top_k": 10}, 200)
    step(R.EVIDENCE, "gather_evidence", "finished", "sq-03", "Found 5 passages and 1 table")
    step(R.MULTIMODAL, "read_visuals", sq="sq-03", seconds=0.3)
    tool(R.MULTIMODAL, "get_visual", {"element_id": b_fig.element_id}, 55)
    model(R.MULTIMODAL, "figure", 1500, 250, 3300, 1)
    step(R.MULTIMODAL, "read_visuals", "finished", "sq-03", "Read 1 figure; 1 value disagrees with the text")
    step(R.SYNTHESIS, "write_report", seconds=0.3)
    model(R.SYNTHESIS, "synthesis", 7000, 1200, 9000)
    step(R.SYNTHESIS, "write_report", "finished", message="Wrote 11 claims", seconds=2.4)
    step(R.VERIFICATION, "verify_claims", seconds=0.3)
    for source in ("a_res", "b_res"):
        tool(R.VERIFICATION, "check_quote", {"evidence_id": ev[source].evidence_id}, 12)
    model(R.VERIFICATION, "verification", 6000, 900, 7000)
    step(
        R.VERIFICATION,
        "verify_claims",
        "finished",
        message="9 supported, 1 partly supported, 1 contradicted",
        seconds=2,
    )
    emit(api.ReportEvent, 0.4, report=answer)
    emit(api.StatusEvent, 0.2, status="completed")

    error = trace.RunError(
        node="gather_evidence",
        code="timeout",
        message="The graph query timed out.",
        recovered=True,
        at=T0 + timedelta(seconds=9),
    )
    manifest = trace.RunManifest(
        experiment_id="E6",
        config_hash="sample",
        corpus_version="sample",
        corpus_sha256="0" * 64,
        index_version="sample",
        graph_version="sample",
        llm="sample-llm",
        vlm=vlm,
        text_embedding="sample-embedding",
        reranker="sample-reranker",
        visual_embedding="sample-visual",
        code_version="sample",
    )
    totals = api.RunTotals(
        llm_calls=len(usage),
        tool_calls=len(tool_calls),
        input_tokens=sum(u.input_tokens for u in usage),
        output_tokens=sum(u.output_tokens for u in usage),
        cost_usd=sum(u.cost_usd or 0 for u in usage),
        latency_ms=(clock[0] - T0).total_seconds() * 1000,
    )

    def run(run_id, rep, experiment="E6", status="completed", hours=0, **extra) -> api.RunDetail:
        start = T0 + timedelta(hours=hours)
        return api.RunDetail(
            run_id=run_id,
            question=extra.pop("question", None) or rep.question,
            experiment_id=experiment,
            status=status,
            created_at=start,
            finished_at=None if status == "awaiting_review" else start + timedelta(milliseconds=totals.latency_ms),
            report=rep,
            answer_status=rep.status if rep else None,
            draft_version=1 if rep else 0,
            manifest=manifest.model_copy(update={"experiment_id": experiment}),
            **extra,
        )

    full = {"totals": totals, "plan": plan, "usage": usage, "tool_calls": tool_calls, "errors": [error]}
    runs = [
        run("sample-review", answer, status="awaiting_review", hours=4, **full),
        run("sample-answered", answer, hours=3, **full),
        run(
            "sample-abstained",
            abstained,
            hours=2,
            totals=api.RunTotals(
                llm_calls=2, tool_calls=6, input_tokens=4000, output_tokens=300, cost_usd=0.002, latency_ms=9000
            ),
        ),
        run(
            "sample-baseline",
            baseline,
            "E0",
            hours=1,
            totals=api.RunTotals(llm_calls=1, input_tokens=200, output_tokens=150, cost_usd=0.001, latency_ms=3000),
        ),
        run(
            "sample-failed",
            None,
            status="failed",
            question="A sample run that stopped before it had an answer",
            totals=api.RunTotals(llm_calls=1, input_tokens=1000, output_tokens=300, latency_ms=4000),
            errors=[
                trace.RunError(
                    node="gather_evidence",
                    code="qdrant_unavailable",
                    message="The passage index did not answer after 3 attempts.",
                    recovered=False,
                    at=T0,
                )
            ],
        ),
    ]

    # --- graph ---
    G, T, X = graph.GraphEntity, graph.EntityType, graph.RelationType
    entities = {
        name: G(entity_id=G.make_id(kind, name), type=kind, name=name, aliases=aliases, paper_ids=ids)
        for name, kind, ids, aliases in [
            (a.id, T.PAPER, [a.id], [a.title]),
            (b.id, T.PAPER, [b.id], [b.title]),
            ("SampleNet-A", T.MODEL, [a.id], []),
            ("SampleNet-B", T.MODEL, [b.id], ["SNB"]),
            ("Placeholder-CXR", T.DATASET, [a.id, b.id], []),
            ("Example-Reports", T.DATASET, [b.id], []),
            ("F1", T.METRIC, [a.id, b.id], []),
            ("Report generation", T.TASK, [a.id, b.id], []),
        ]
    }

    def edge(kind, source, target, paper, key, status="verified", result=None):
        s, t = entities[source].entity_id, entities[target].entity_id
        return graph.GraphEdge(
            edge_id=graph.GraphEdge.make_id(kind, s, t, paper.id, result),
            type=kind,
            source_id=s,
            target_id=t,
            paper_id=paper.id,
            evidence_ids=[ev[key].evidence_id],
            result=result,
            method="llm",
            extractor="sample-llm",
            status=status,
            confidence=0.9,
        )

    def f1(value):
        return graph.MetricResult(
            value=value, raw_text=f"{value:.2f}", dataset_id="dataset:placeholder-cxr", split="test"
        )

    edges = [
        edge(X.USES_MODEL, a.id, "SampleNet-A", a, "a_arch"),
        edge(X.USES_MODEL, b.id, "SampleNet-B", b, "b_arch"),
        edge(X.TRAINED_ON, "SampleNet-A", "Placeholder-CXR", a, "a_data"),
        edge(X.TRAINED_ON, "SampleNet-B", "Placeholder-CXR", b, "b_data"),
        edge(X.TRAINED_ON, "SampleNet-B", "Example-Reports", b, "b_data"),
        edge(X.EVALUATED_ON, "SampleNet-A", "Placeholder-CXR", a, "a_res"),
        edge(X.EVALUATED_ON, "SampleNet-B", "Placeholder-CXR", b, "b_res"),
        edge(X.REPORTS_METRIC, "SampleNet-A", "F1", a, "a_res", result=f1(0.5)),
        edge(X.REPORTS_METRIC, "SampleNet-B", "F1", b, "b_res", result=f1(0.6)),
        edge(X.ADDRESSES_TASK, "SampleNet-A", "Report generation", a, "a_arch"),
        edge(X.ADDRESSES_TASK, "SampleNet-B", "Report generation", b, "b_arch"),
        edge(X.COMPARES_WITH, "SampleNet-B", "SampleNet-A", b, "b_res", "rejected"),
    ]
    view = api.GraphView(entities=list(entities.values()), edges=edges)

    # --- experiments: round, obviously invented numbers ---
    from mari.contracts.experiment import load_experiments

    configs = load_experiments(HERE.parents[1] / "configs" / "experiments")
    fake = {
        "recall_10": {"E1": 0.5, "E2": 0.6, "E3": 0.6, "E4": 0.7, "E5": 0.7, "E6": 0.7, "S1": 0.6},
        "correctness": {"E0": 0.2, "E1": 0.4, "E2": 0.4, "E3": 0.5, "E4": 0.5, "E5": 0.6, "E6": 0.6, "S1": 0.5},
        "unsupported_rate": {"E1": 0.4, "E2": 0.4, "E3": 0.3, "E4": 0.3, "E5": 0.3, "E6": 0.1, "S1": 0.2},
        "latency_s": {"E0": 5, "E1": 10, "E2": 10, "E3": 15, "E4": 20, "E5": 30, "E6": 40, "S1": 30},
    }
    groups = {"text": 20, "table": 20, "figure": 20, "cross_paper": 20, "multi_hop": 10, "unanswerable": 10}
    summaries, differences = [], []
    for config in configs.values():
        metrics = []
        for name, values in fake.items():
            if config.experiment_id not in values:
                continue
            value, half = values[config.experiment_id], 5 if name == "latency_s" else 0.1
            metrics.append(
                api.MetricEstimate(metric=name, n=100, value=value, ci_low=max(0, value - half), ci_high=value + half)
            )
            if name == "correctness":
                metrics += [
                    api.MetricEstimate(
                        metric=name, group=g, n=n, value=value, ci_low=max(0, value - 0.2), ci_high=min(1, value + 0.2)
                    )
                    for g, n in groups.items()
                ]
            if config.compare_with in values:
                d = value - values[config.compare_with]
                differences.append(
                    api.PairedDifference(
                        metric=name,
                        experiment_id=config.experiment_id,
                        baseline_id=config.compare_with,
                        n=100,
                        difference=d,
                        ci_low=d - half * 0.8,
                        ci_high=d + half * 0.8,
                    )
                )
        summaries.append(
            api.ExperimentSummary(
                experiment_id=config.experiment_id,
                name=config.name,
                tests=config.tests,
                compare_with=config.compare_with,
                questions_done=100,
                metrics=metrics,
            )
        )

    for paper in papers.values():
        paper.pdf.save(PUBLIC / f"{paper.id}.pdf", garbage=4, deflate=True, no_new_id=True)

    def dump(item):
        return item.model_dump(mode="json")

    return {
        "papers": {p.id: dump(p.detail()) for p in papers.values()},
        "pages": {
            p.id: {
                str(i.page): dump(
                    api.PageContent(paper_id=p.id, page=i, elements=[e for e in p.elements if e.region.page == i.page])
                )
                for i in p.pages()
            }
            for p in papers.values()
        },
        "evidence": {e.evidence_id: dump(e) for e in ev.values()},
        "runs": [dump(r) for r in runs],
        "script": script,
        "graph": dump(view),
        "experiments": dump(api.ExperimentOverview(experiments=summaries, differences=differences)),
        "health": dump(
            api.HealthResponse(
                ok=True,
                version="sample",
                services=[api.ServiceHealth(name=n, ok=True) for n in ("database", "qdrant", "neo4j", "agents")],
            )
        ),
    }


if __name__ == "__main__":
    shutil.rmtree(PUBLIC, ignore_errors=True)
    PUBLIC.mkdir(parents=True)
    shutil.copy(HERE.parent / "public" / "favicon.svg", PUBLIC.parent / "favicon.svg")
    data = build()
    (HERE / "data.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"Wrote {len(data['papers'])} sample papers and {len(data['runs'])} sample runs to {HERE}")
