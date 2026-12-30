"""PyMuPDF helpers: page facts, cropping, and an independent check of the parser's text."""

from __future__ import annotations

import re
from collections import Counter
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import pymupdf

from ..contracts.base import BBox
from ..contracts.documents import PageInfo
from ..contracts.evidence import normalise_for_match
from ..contracts.labels import caption_label

_STRONG_CAPTION = re.compile(r"^\W*\w+\.?\s*[A-Z]?\d{1,3}\s*[.:|]\s+\S", re.IGNORECASE)
_TOKEN = re.compile(r"[^\W_]+")


def tokens(text: str) -> list[str]:
    return _TOKEN.findall(normalise_for_match(text).replace("-", " "))


class PdfFile:
    """The original PDF. Coordinates are fractions of the page as displayed, like everywhere else."""

    def __init__(self, path: Path) -> None:
        self._document = pymupdf.open(path)
        if self._document.needs_pass:
            raise ValueError(f"{path.name} is password-protected")
        self._words: dict[int, list[tuple[float, float, float, float, str]]] = {}
        self._ink: tuple[int, np.ndarray] | None = None
        self._spans: dict[int, list[tuple[float, float, str, int]]] = {}
        self._body_fonts: list[str] | None = None
        self._captions: dict[int, list[tuple[str, BBox, str, str]]] = {}
        self._plain_sentences: set[str] | None = None

    def __enter__(self) -> PdfFile:
        return self

    def __exit__(self, *_: object) -> None:
        self._document.close()

    @property
    def page_count(self) -> int:
        return self._document.page_count

    def words(self, page: int) -> list[tuple[float, float, str]]:
        """(x, y, word) with the word's centre in page fractions."""
        return [((x0 + x1) / 2, (y0 + y1) / 2, word) for x0, y0, x1, y1, word in self._boxes(page)]

    def _boxes(self, page: int) -> list[tuple[float, float, float, float, str]]:
        if page not in self._words:
            source = self._document[page - 1]
            rect, matrix = source.rect, source.rotation_matrix
            found = []
            for x0, y0, x1, y1, word, *_ in source.get_text("words"):
                box = pymupdf.Rect(x0, y0, x1, y1) * matrix
                found.append(
                    (box.x0 / rect.width, box.y0 / rect.height, box.x1 / rect.width, box.y1 / rect.height, word)
                )
            self._words[page] = found
        return self._words[page]

    def _fonts(self, page: int) -> list[tuple[float, float, str, int]]:
        """(x, y, font with size, characters) of every span on the page, with the centre in page fractions."""
        if page not in self._spans:
            source = self._document[page - 1]
            width, height, matrix = source.rect.width, source.rect.height, source.rotation_matrix
            found = []
            for block in source.get_text("dict", flags=pymupdf.TEXTFLAGS_TEXT)["blocks"]:
                for span in (span for line in block["lines"] for span in line["spans"]):
                    centre = pymupdf.Rect(span["bbox"]) * matrix
                    name = _font_name(span)
                    letters = len(span["text"].strip())
                    x, y = (centre.x0 + centre.x1) / 2 / width, (centre.y0 + centre.y1) / 2 / height
                    found.append((x, y, name, letters))
            self._spans[page] = found
        return self._spans[page]

    def is_body_font(self, page: int, box: BBox) -> bool:
        """Whether the text in ``box`` is set like the running text of the paper, unlike the words in a drawing.

        True when the PDF has no text there, because then nothing can be said.
        """
        inside = [
            (name, letters)
            for x, y, name, letters in self._fonts(page)
            if box.x0 <= x <= box.x1 and box.y0 <= y <= box.y1
        ]
        body = sum(letters for name, letters in inside if name in self.body_fonts)
        return body >= 0.4 * sum(letters for _, letters in inside)

    def main_font(self, page: int, box: BBox) -> str | None:
        """The font of most of the text in ``box``."""
        counts: Counter[str] = Counter()
        for x, y, name, letters in self._fonts(page):
            if box.x0 <= x <= box.x1 and box.y0 <= y <= box.y1:
                counts[name] += letters
        return counts.most_common(1)[0][0] if counts else None

    @property
    def body_fonts(self) -> list[str]:
        """The fonts of the running text, the most common first."""
        if self._body_fonts is None:
            counts: Counter[str] = Counter()
            for number in range(1, self.page_count + 1):
                for _, _, name, letters in self._fonts(number):
                    counts[name] += letters
            self._body_fonts = [name for name, letters in counts.most_common() if letters >= 0.08 * counts.total()]
        return self._body_fonts

    def ink(self, page: int) -> np.ndarray:
        """The page at 72 dpi, True where something is printed. Only the last page is kept."""
        if self._ink is None or self._ink[0] != page:
            image = self._document[page - 1].get_pixmap(dpi=72, colorspace=pymupdf.csGRAY, alpha=False)
            pixels = np.frombuffer(image.samples, dtype=np.uint8).reshape(image.height, image.stride)
            self._ink = (page, pixels[:, : image.width] < 235)
        return self._ink[1]

    def images(self, page: int) -> list[tuple[float, float, float, float]]:
        """The regions of the raster images, without backgrounds that cover the page."""
        source = self._document[page - 1]
        width, height = source.rect.width, source.rect.height
        found = []
        for image in source.get_image_info():
            box = pymupdf.Rect(image["bbox"]) & source.rect
            if not box.is_empty and box.get_area() < 0.9 * source.rect.get_area():
                found.append((box.x0 / width, box.y0 / height, box.x1 / width, box.y1 / height))
        return found

    def has_graphics(self, page: int, box: BBox) -> bool:
        """Whether an image or a drawing lies in ``box``, more than a single line."""
        source = self._document[page - 1]
        width, height = source.rect.width, source.rect.height
        area = pymupdf.Rect(box.x0 * width, box.y0 * height, box.x1 * width, box.y1 * height)
        found = sum(area.intersects(pymupdf.Rect(image["bbox"])) for image in source.get_image_info()) * 3
        for drawing in source.get_cdrawings():
            found += area.contains(pymupdf.Rect(drawing["rect"]) * source.rotation_matrix)
            if found >= 3:
                break
        return found >= 3

    def frames(self, page: int) -> list[tuple[float, float, float, float]]:
        """Boxes drawn around something, such as an example dialogue: between a tenth and two thirds of the page."""
        source = self._document[page - 1]
        width, height, matrix = source.rect.width, source.rect.height, source.rotation_matrix
        found = []
        for drawing in source.get_cdrawings():
            box = pymupdf.Rect(drawing["rect"]) * matrix
            if box.width > 0.3 * width and 0.08 * height < box.height < 0.7 * height:
                found.append((box.x0 / width, box.y0 / height, box.x1 / width, box.y1 / height))
        return found

    def rules(self, page: int) -> list[tuple[float, float, float]]:
        """Horizontal lines, and edges of coloured rows, as (left, right, height on the page).

        Pieces that touch are joined.
        """
        source = self._document[page - 1]
        width, height, matrix = source.rect.width, source.rect.height, source.rotation_matrix
        pieces = []
        for drawing in source.get_cdrawings():
            for item in drawing["items"]:
                if item[0] == "l":
                    box = pymupdf.Rect(item[1], item[2])
                elif item[0] == "re":
                    box = pymupdf.Rect(item[1])
                else:
                    continue
                box.normalize()
                box = box * matrix
                if box.width > 4 and box.height < 0.4 * source.rect.height:
                    edges = {box.y0, box.y1} if box.height > 2 else {(box.y0 + box.y1) / 2}
                    pieces += [(round(y / height, 3), box.x0 / width, box.x1 / width) for y in edges]
        joined: list[tuple[float, float, float]] = []
        for y, x0, x1 in sorted(pieces):
            if joined and abs(joined[-1][2] - y) < 0.002 and x0 <= joined[-1][1] + 0.008:
                joined[-1] = (joined[-1][0], max(joined[-1][1], x1), joined[-1][2])
            else:
                joined.append((x0, x1, y))
        return [line for line in joined if line[1] - line[0] > 0.1]

    def page_info(self, page: int) -> PageInfo:
        source = self._document[page - 1]
        return PageInfo(
            page=page,
            page_label=source.get_label() or None,
            width_pt=source.rect.width,
            height_pt=source.rect.height,
            word_count=len(self.words(page)),
        )

    def text_in(self, page: int, box: BBox, margin: float = 0.006) -> str:
        return " ".join(
            word
            for x, y, word in self.words(page)
            if box.x0 - margin <= x <= box.x1 + margin and box.y0 - margin <= y <= box.y1 + margin
        )

    def layout_text(self, page: int, box: BBox) -> str:
        """The words inside ``box``, line by line, with ' | ' where a wide gap separates two columns."""
        words = sorted(
            (
                w
                for w in self._boxes(page)
                if box.x0 <= (w[0] + w[2]) / 2 <= box.x1 and box.y0 <= (w[1] + w[3]) / 2 <= box.y1
            ),
            key=lambda w: (w[1] + w[3]) / 2,
        )
        lines: list[list[tuple[float, float, float, float, str]]] = []
        for word in words:
            middle = (word[1] + word[3]) / 2
            if lines and middle <= max(lines[-1][0][3], lines[-1][0][1] + 0.004):
                lines[-1].append(word)
            else:
                lines.append([word])
        output = []
        for line in lines:
            line.sort()
            text = line[0][4]
            for left, right in pairwise(line):
                text += (" | " if right[0] - left[2] > 0.012 else " ") + right[4]
            output.append(text)
        return "\n".join(output)

    def text_blocks(self, page: int, box: BBox) -> list[tuple[BBox, list[str]]]:
        """PyMuPDF's own text blocks (region, lines) whose centre is inside ``box``, in the order of the file."""
        source = self._document[page - 1]
        width, height, matrix = source.rect.width, source.rect.height, source.rotation_matrix
        found = []
        for x0, y0, x1, y1, text, _, kind in source.get_text("blocks"):
            area = (pymupdf.Rect(x0, y0, x1, y1) * matrix) & source.rect
            lines = [" ".join(line.split()) for line in text.splitlines() if line.strip()]
            if kind != 0 or not lines or area.is_empty:
                continue
            region = BBox(x0=area.x0 / width, y0=area.y0 / height, x1=area.x1 / width, y1=area.y1 / height)
            if box.x0 <= (region.x0 + region.x1) / 2 <= box.x1 and box.y0 <= (region.y0 + region.y1) / 2 <= box.y1:
                found.append((region, lines))
        return found

    def _caption_lines(self, page: int) -> list[tuple[str, BBox, str, str]]:
        """(label, region, text, font of the label) of everything on the page that is worded like a caption."""
        if page in self._captions:
            return self._captions[page]
        source = self._document[page - 1]
        width, height, matrix = source.rect.width, source.rect.height, source.rotation_matrix
        found = []
        for block in source.get_text("dict", flags=pymupdf.TEXTFLAGS_TEXT)["blocks"]:
            lines = [(line["bbox"], "".join(span["text"] for span in line["spans"])) for line in block["lines"]]
            starts = []
            for number, (_, text) in enumerate(lines):
                label = caption_label(text)
                # Inside a block, a line that merely begins with "Figure 3" is more likely to be running text.
                if label and (number == 0 or _STRONG_CAPTION.match(text)):
                    starts.append((number, label))
            for (first, label), (after, _) in zip(starts, [*starts[1:], (len(lines), "")], strict=False):
                after = _end_of_caption([bounds for bounds, _ in lines], first, after)
                box = pymupdf.Rect(lines[first][0])
                for bounds, _ in lines[first:after]:
                    box |= pymupdf.Rect(bounds)
                box = (box * matrix) & source.rect
                region = BBox(x0=box.x0 / width, y0=box.y0 / height, x1=box.x1 / width, y1=box.y1 / height)
                span = next(span for span in block["lines"][first]["spans"] if span["text"].strip())
                text = " ".join(" ".join(t for _, t in lines[first:after]).split())
                found.append((label, region, text, _font_name(span)))
        self._captions[page] = found
        return found

    def is_sentence(self, text: str) -> bool:
        """Whether ``text`` is worded like a caption but is running text, as in "(see) Table 2. General models ...".

        Such text has the font of the running text, in a paper whose captions begin in another font.
        """
        if self._plain_sentences is None:
            every = [c for page in range(1, self.page_count + 1) for c in self._caption_lines(page)]
            plain = [c for c in every if self.body_fonts and c[3] == self.body_fonts[0]]
            self._plain_sentences = {_start(c[2]) for c in plain} if len(plain) < 0.4 * len(every) else set()
        return _start(text) in self._plain_sentences

    def captions(self, page: int) -> dict[str, tuple[BBox, str]]:
        """The captions PyMuPDF sees: a second opinion for the ones MinerU merged.

        Label to (region, text), without the rows of a table that follow in the same block.
        """
        found: dict[str, tuple[BBox, str]] = {}
        for label, region, text, _ in self._caption_lines(page):
            if not self.is_sentence(text):
                found.setdefault(label, (region, text))
        return found

    def text_match(self, page: int, box: BBox, text: str) -> float | None:
        """Share of the words in ``text`` that the PDF really has inside ``box``. None when there is nothing to check.

        Compared as joined characters as well, because line-break hyphens split words differently in the two readers.
        """
        wanted = Counter(tokens(text))
        if not wanted or not self.words(page):
            return None
        printed = tokens(self.text_in(page, box))
        available, joined = Counter(printed), "".join(printed)
        hits = sum(
            count if len(word) > 3 and word in joined else min(count, available[word]) for word, count in wanted.items()
        )
        return round(hits / wanted.total(), 4)

    def crop(self, page: int, box: BBox, target: Path, dpi: int = 200, max_side: int = 2400) -> None:
        """Save the region as PNG. Taken from the PDF itself, so it does not depend on the parser's own crops."""
        source = self._document[page - 1]
        width, height = source.rect.width, source.rect.height
        pad = 3
        clip = pymupdf.Rect(
            box.x0 * width - pad, box.y0 * height - pad, box.x1 * width + pad, box.y1 * height + pad
        ) & pymupdf.Rect(0, 0, width, height)
        scale = min(dpi / 72, max_side / max(clip.width, clip.height))
        target.parent.mkdir(parents=True, exist_ok=True)
        source.get_pixmap(matrix=pymupdf.Matrix(scale, scale), clip=clip, alpha=False).save(target)

    def draw_boxes(
        self, page: int, boxes: list[tuple[BBox, str, tuple[float, float, float]]], target: Path, dpi: int = 110
    ) -> None:
        """Save the page with labelled boxes on top. The PDF on disk is not changed."""
        copy = pymupdf.open()
        copy.insert_pdf(self._document, from_page=page - 1, to_page=page - 1)
        sheet = copy[0]
        width, height = sheet.rect.width, sheet.rect.height
        back = sheet.derotation_matrix
        for box, label, colour in boxes:
            rect = pymupdf.Rect(box.x0 * width, box.y0 * height, box.x1 * width, box.y1 * height)
            sheet.draw_rect(rect * back, color=colour, width=1)
            sheet.insert_text(pymupdf.Point(rect.x0 + 1, max(rect.y0 - 1, 6)) * back, label, fontsize=6, color=colour)
        target.parent.mkdir(parents=True, exist_ok=True)
        sheet.get_pixmap(dpi=dpi, alpha=False).save(target)
        copy.close()


def _font_name(span: dict[str, Any]) -> str:
    return f"{span['font'].split('+')[-1]} {round(span['size'] * 2) / 2}"


def _start(text: str) -> str:
    return "".join(tokens(text))[:24]


def _end_of_caption(lines: list[tuple[float, float, float, float]], first: int, after: int) -> int:
    """Where the rows of a table begin, when its caption and its rows are one text block: two lines side by side."""
    for number in range(first + 1, after - 1):
        (_, y0, x1, y1), (next_x0, next_y0, _, next_y1) = lines[number], lines[number + 1]
        if min(y1, next_y1) - max(y0, next_y0) > 0.6 * (y1 - y0) and next_x0 - x1 > y1 - y0:
            return number
    return after


def without_heavy_drawings(source: Path, target: Path, limit: int = 2_000_000) -> list[int]:
    """Copy a PDF without the line art of pages that have more than ``limit`` bytes of drawing commands.

    Such pages, usually scatter plots with every point drawn, make the parser need more than 10 GB of memory. The text
    and its position stay the same, and crops are taken from the original. Returns the changed pages; when there are
    none, nothing is written.
    """
    with pymupdf.open(source) as document:
        heavy = [page.number + 1 for page in document if len(page.read_contents()) > limit]
        for number in heavy:
            page = document[number - 1]
            page.add_redact_annot(page.rect, fill=False, cross_out=False)
            page.apply_redactions(
                images=pymupdf.PDF_REDACT_IMAGE_NONE,
                graphics=pymupdf.PDF_REDACT_LINE_ART_REMOVE_IF_TOUCHED,
                text=pymupdf.PDF_REDACT_TEXT_NONE,
            )
        if heavy:
            document.save(target, garbage=1)
    return heavy
