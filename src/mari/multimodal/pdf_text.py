"""Words the PDF itself holds inside a figure. Vector charts have them; scanned or bitmap figures do not."""

from __future__ import annotations

import itertools
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import pymupdf

from ..contracts.documents import PageRegion
from .numbers import numbers_in


@dataclass(frozen=True)
class PrintedWord:
    x0: float
    y0: float
    x1: float
    y1: float
    text: str


def words_in_region(pdf: Path, region: PageRegion) -> list[PrintedWord]:
    with pymupdf.open(pdf) as document:
        page = document[region.page - 1]
        width, height = page.rect.width, page.rect.height
        box = pymupdf.Rect(
            region.bbox.x0 * width, region.bbox.y0 * height, region.bbox.x1 * width, region.bbox.y1 * height
        )
        words = []
        for item in page.get_text("words"):
            # Word positions ignore the page's rotation, but our boxes describe the page as it is displayed.
            place = pymupdf.Rect(item[:4]) * page.rotation_matrix
            place.normalize()
            if box.contains((place.tl + place.br) / 2):
                words.append(PrintedWord(place.x0, place.y0, place.x1, place.y1, item[4]))
        return words


def region_size(pdf: Path, region: PageRegion) -> tuple[float, float]:
    """Width and height of a region in points."""
    with pymupdf.open(pdf) as document:
        page = document[region.page - 1]
        box = region.bbox
        return (box.x1 - box.x0) * page.rect.width, (box.y1 - box.y0) * page.rect.height


def make_upright(words: list[PrintedWord], turned: int) -> list[PrintedWord]:
    """Positions as they would be if text turned clockwise by ``turned`` degrees were printed normally."""
    if turned == 90:
        return [PrintedWord(w.y0, -w.x1, w.y1, -w.x0, w.text) for w in words]
    if turned == 270:
        return [PrintedWord(-w.y1, w.x0, -w.y0, w.x1, w.text) for w in words]
    return words


def turned_by(pdf: Path, region: PageRegion) -> int:
    """Degrees clockwise by which text in a region is turned: 0, 90 or 270. Wide tables are often printed sideways."""
    counts = {0: 0, 90: 0, 270: 0}
    with pymupdf.open(pdf) as document:
        page = document[region.page - 1]
        box = pymupdf.Rect(
            region.bbox.x0 * page.rect.width,
            region.bbox.y0 * page.rect.height,
            region.bbox.x1 * page.rect.width,
            region.bbox.y1 * page.rect.height,
        )
        # Directions, like word positions, are given for the page before it is rotated.
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                place = pymupdf.Rect(line["bbox"]) * page.rotation_matrix
                place.normalize()
                if not box.contains((place.tl + place.br) / 2):
                    continue
                x, y = line["dir"]
                angle = (round(math.degrees(math.atan2(y, x))) + page.rotation) % 360
                if angle in counts:
                    counts[angle] += sum(len(span["text"]) for span in line["spans"])
    # The title of a vertical axis is sideways text too, so sideways text has to be most of it.
    total = sum(counts.values())
    return next((angle for angle in (90, 270) if total and counts[angle] > 0.6 * total), 0)


def without_axis_ticks(words: list[PrintedWord]) -> list[PrintedWord]:
    """Drop the scale of each axis.

    A bar that a model guesses to be 0.8 would otherwise be "confirmed" by the 0.8 on the axis. A scale is three or
    more numbers in one line, evenly spaced on the page and in value (or in ratio, for a logarithmic axis).
    """
    numeric = [(word, float(found[0].value)) for word in words if len(found := numbers_in(word.text)) == 1]
    ticks: set[PrintedWord] = set()
    for vertical in (False, True):
        lines: dict[int, list[tuple[PrintedWord, float]]] = defaultdict(list)
        for word, value in numeric:
            # Labels of a vertical axis share their right edge, labels of a horizontal axis share their baseline.
            edge = word.x1 if vertical else word.y1
            lines[round(edge / 2)].append((word, value))
        for key in list(lines):
            line = sorted(lines[key] + lines.get(key + 1, []), key=lambda item: item[0].y0 if vertical else item[0].x0)
            ticks |= _scales_in(line, vertical)
    return [word for word in words if word not in ticks]


def _scales_in(line: list[tuple[PrintedWord, float]], vertical: bool) -> set[PrintedWord]:
    found: set[PrintedWord] = set()

    def centre(word: PrintedWord) -> float:
        return (word.y0 + word.y1) / 2 if vertical else (word.x0 + word.x1) / 2

    start = 0
    while start + 2 < len(line):
        end = start + 2
        while end < len(line) and _regular(line[start : end + 1], centre):
            end += 1
        if end - start >= 3:
            found |= {word for word, _ in line[start:end]}
            start = end - 1  # the last tick of one panel can be the first of the next
        else:
            start += 1
    return found


def _regular(items: list[tuple[PrintedWord, float]], centre) -> bool:  # type: ignore[no-untyped-def]
    places = [centre(word) for word, _ in items]
    values = [value for _, value in items]
    gaps = [b - a for a, b in itertools.pairwise(places)]
    if min(gaps) <= 0 or max(gaps) - min(gaps) > 0.12 * max(gaps):
        return False
    steps = [b - a for a, b in itertools.pairwise(values)]
    if steps[0] != 0 and all(abs(step - steps[0]) <= 0.02 * abs(steps[0]) for step in steps):
        return True
    if min(values) > 0 and values[0] != values[1]:
        ratios = [b / a for a, b in itertools.pairwise(values)]
        return all(abs(ratio - ratios[0]) <= 0.02 * ratios[0] for ratio in ratios)
    return False
