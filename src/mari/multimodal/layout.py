"""Rebuild a table's rows and columns from the position of its words on the page.

The parser often returns a table as plain lines, from which nobody can tell which column a number belongs to. The PDF
still knows: a number belongs to the row label on its left and to the header above it. The result is used to check
values, never as evidence, so whatever cannot be placed is simply left out.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from statistics import median

from ..contracts.documents import TableCell, TableData
from .pdf_text import PrintedWord
from .tables import TableGrid, is_unclosed, is_value


@dataclass
class _Segment:
    """Words of one line that belong together because the gaps between them are ordinary spaces."""

    x0: float
    x1: float
    text: str


def grid_from_words(words: Sequence[PrintedWord]) -> TableGrid | None:
    """``words`` must be upright. None when no line with values or no header is found."""
    if not words:
        return None
    size = median(word.y1 - word.y0 for word in words)
    lines = [_segments(line, size) for line in _lines(words, size)]
    body = [index for index, line in enumerate(lines) if any(is_value(s.text) for s in line[1:])]
    if not body or body[0] == 0:
        return None
    columns = _columns([s for index in body for s in lines[index][1:] if is_value(s.text)])

    names = ["", *[" > ".join(_over(column, lines[: body[0]])) for column in columns]]
    width = len(names)
    cells = [TableCell(row=0, col=column, text=name, is_header=True) for column, name in enumerate(names)]
    open_cells: dict[int, TableCell] = {}
    row = 1
    for line in lines[body[0] :]:
        placed = [(s, [n for n, c in enumerate(columns, 1) if s.x0 < c.x1 and s.x1 > c.x0]) for s in line]
        values = {hits[0]: s.text for s, hits in placed if len(hits) == 1 and is_value(s.text)}
        label = " ".join(s.text for s, hits in placed if s.x1 <= columns[0].x0 or (not hits and s is line[0]))
        if values and not label and _continues(open_cells, values):
            # An interval that is broken over two lines: '0.81 (0.79,' and below it '0.83)'.
            for column, text in values.items():
                open_cells[column].text += f" {text}"
            continue
        if values:
            cells.append(TableCell(row=row, col=0, text=label))
            open_cells = {column: TableCell(row=row, col=column, text=text) for column, text in values.items()}
            cells += open_cells.values()
        else:  # a line without values names the group of rows below it
            open_cells = {}
            text = " ".join(s.text for s in line)
            cells.append(TableCell(row=row, col=0, text=text, col_span=width))
        row += 1
    return TableGrid(TableData(n_rows=row, n_cols=width, cells=cells))


def _continues(above: dict[int, TableCell], values: dict[int, str]) -> bool:
    return all(column in above and is_unclosed(above[column].text) for column in values)


def _lines(words: Sequence[PrintedWord], size: float) -> list[list[PrintedWord]]:
    lines: list[list[PrintedWord]] = []
    middle = float("-inf")
    for word in sorted(words, key=lambda w: (w.y0 + w.y1) / 2):
        centre = (word.y0 + word.y1) / 2
        if centre - middle > 0.45 * size:
            lines.append([])
            middle = centre
        lines[-1].append(word)
    return [sorted(line, key=lambda w: w.x0) for line in lines]


def _segments(line: Sequence[PrintedWord], size: float) -> list[_Segment]:
    found: list[_Segment] = []
    for word in line:
        if found and word.x0 - found[-1].x1 < 0.5 * size:
            found[-1].text += f" {word.text}"
            found[-1].x1 = max(found[-1].x1, word.x1)
        else:
            found.append(_Segment(word.x0, word.x1, word.text))
    return found


def _columns(values: Sequence[_Segment]) -> list[_Segment]:
    """Values that share a horizontal stretch of the page are one column."""
    columns: list[_Segment] = []
    for value in sorted(values, key=lambda s: s.x0):
        if columns and value.x0 < columns[-1].x1:
            columns[-1].x1 = max(columns[-1].x1, value.x1)
        else:
            columns.append(_Segment(value.x0, value.x1, ""))
    return columns


def _over(column: _Segment, header: Sequence[Sequence[_Segment]]) -> list[str]:
    """Header texts above a column, from top to bottom. A merged header stands above several columns."""
    return [s.text for line in header for s in line if s.x0 < column.x1 and s.x1 > column.x0]
