"""Where a figure or table really ends on the page, measured from what is printed there.

The parser often marks only a part of a wide figure, or leaves out rows of a table. The page itself shows how far the
drawing or the rows go on before running text, another figure or the margin begins.
"""

from __future__ import annotations

import numpy as np

from .pdf import PdfFile

Box = tuple[float, float, float, float]

_MARGIN = 0.03  # outside this band a page has only running heads and stamps
_GAP = 0.03  # white space that may lie inside one figure, in page heights
_SMALLEST_IMAGE = 0.01  # share of the page


def area(box: Box) -> float:
    return max(box[2] - box[0], 0) * max(box[3] - box[1], 0)


def union(boxes: list[Box]) -> Box:
    return (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))


def shared(a: Box, b: Box) -> float:
    return area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))


def ink_share(pdf: PdfFile, page: int, box: Box) -> float:
    """Share of the pixels in ``box`` that are not white."""
    cut = _cut(pdf.ink(page), box)
    return float(cut.mean()) if cut.size else 0.0


def _cut(ink: np.ndarray, box: Box) -> np.ndarray:
    height, width = ink.shape
    x0, y0, x1, y1 = (min(max(value, 0.0), 1.0) for value in box)
    return ink[round(y0 * height) : round(y1 * height), round(x0 * width) : round(x1 * width)]


def _last_ink(marks: np.ndarray, largest_gap: float) -> int:
    """How many places from the start are reached without crossing more than ``largest_gap`` empty ones."""
    reached = 0
    for place in np.flatnonzero(marks):
        if place - reached > largest_gap:
            break
        reached = int(place) + 1
    return reached


def _blocked(barriers: list[Box], strip: Box) -> list[Box]:
    """The barriers that reach into ``strip`` by more than a hair."""
    x0, y0, x1, y1 = strip
    return [b for b in barriers if min(b[2], x1) - max(b[0], x0) > 0.004 and min(b[3], y1) - max(b[1], y0) > 0.004]


def grow(pdf: PdfFile, page: int, box: Box, barriers: list[Box], hidden: list[Box], down: bool = True) -> Box:
    """Extend ``box`` over the drawing around it, up to a barrier or the margin.

    Args:
        barriers: areas that belong to something else, such as running text, captions and other figures.
        hidden: areas whose ink does not count, such as running heads.
        down: whether the box may also grow downwards.
    """
    ink = pdf.ink(page).copy()
    for other in (*barriers, *hidden):
        _cut(ink, other)[:] = False
    # What already reaches into the box cannot stop it.
    barriers = [b for b in barriers if shared(b, box) < 0.3 * area(b)]
    height, width = ink.shape
    for _ in range(3):
        before = box
        x0, y0, x1, y1 = box
        right = min((b[0] for b in _blocked(barriers, (x1, y0, 1, y1))), default=1 - _MARGIN)
        marks = _cut(ink, (x1, y0, max(right, x1), y1)).any(axis=0)
        x1 += _last_ink(marks, marks.size) / width
        left = max((b[2] for b in _blocked(barriers, (0, y0, x0, y1))), default=_MARGIN)
        marks = _cut(ink, (min(left, x0), y0, x0, y1)).any(axis=0)
        x0 -= _last_ink(marks[::-1], marks.size) / width
        top = max((b[3] for b in _blocked(barriers, (x0, 0, x1, y0))), default=_MARGIN)
        marks = _cut(ink, (x0, min(top, y0), x1, y0)).any(axis=1)
        y0 -= _last_ink(marks[::-1], _GAP * height) / height
        if down:
            bottom = min((b[1] for b in _blocked(barriers, (x0, y1, x1, 1))), default=1 - _MARGIN)
            marks = _cut(ink, (x0, y1, x1, max(bottom, y1))).any(axis=1)
            y1 += _last_ink(marks, _GAP * height) / height
        box = (x0, y0, x1, y1)
        for image in cut_images(pdf, page, box):
            joined = union([box, image])
            if not any(shared(b, joined) > max(shared(b, box), 0.3 * area(b)) for b in barriers):
                box = joined
        if box == before:
            break
    return _trim(pdf.ink(page), box)


def _trim(ink: np.ndarray, box: Box) -> Box:
    """Cut the empty border, such as the transparent edge of an image."""
    height, width = ink.shape
    cut = _cut(ink, box)
    rows, columns = np.flatnonzero(cut.any(axis=1)), np.flatnonzero(cut.any(axis=0))
    if not rows.size:
        return box
    x0, y0, x1, y1 = box
    left, right, top, bottom = (int(place) for place in (columns[0], columns[-1], rows[0], rows[-1]))
    return (
        max(x0, x0 + (left - 2) / width),
        max(y0, y0 + (top - 2) / height),
        min(x1, x0 + (right + 4) / width),
        min(y1, y0 + (bottom + 4) / height),
    )


def ruled_area(
    pdf: PdfFile, page: int, caption: Box, is_above: bool, captions: list[Box], text: list[Box]
) -> Box | None:
    """The area between the first and the last horizontal line of the table that belongs to ``caption``.

    Args:
        is_above: whether the caption stands above the table.
        captions: the other captions on the page.
        text: the paragraphs of running text on the page.
    """
    lines = [line for line in pdf.rules(page) if 0.04 < line[2] < 0.945]
    edge = caption[3] if is_above else caption[1]
    lines = [line for line in lines if (line[2] > edge - 0.004 if is_above else line[2] < edge + 0.004)]
    lines.sort(key=lambda line: line[2] if is_above else -line[2])
    first = next((n for n in lines if abs(n[2] - edge) < 0.05 and n[0] < caption[2] and caption[0] < n[1]), None)
    if first is None:
        return None
    x0, x1, last = first
    for left, right, y in lines:
        if abs(left - x0) > 0.012 or abs(right - x1) > 0.012:
            continue
        low, high = sorted((last, y))
        # A paragraph as wide as a column of the page ends the table. Between two close lines it is a cell.
        between = [b for b in captions if b[2] > x0 and b[0] < x1]
        between += [b for b in text if high - low > 0.12 and min(b[2], x1) - max(b[0], x0) > min(0.7 * (x1 - x0), 0.36)]
        if any(low < (b[1] + b[3]) / 2 < high for b in between):
            break
        last = y
    top, bottom = sorted((first[2], last))
    return (x0, top - 0.002, x1, bottom + 0.002) if bottom - top > 0.02 else None


def cut_images(pdf: PdfFile, page: int, box: Box) -> list[Box]:
    """The images on the page that ``box`` shows only in part."""
    found = []
    for image in pdf.images(page):
        inside = shared(image, box)
        if area(image) > _SMALLEST_IMAGE and 0.05 * area(image) < inside < 0.97 * area(image):
            found.append(image)
    return found
