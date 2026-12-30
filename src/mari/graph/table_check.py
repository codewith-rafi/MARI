"""Does a number stand in line with the names it is said to belong to?

Real tables arrive in three forms: cells, lines with ' | ' between the columns, and lines aligned by spaces. Merged
headers are often lost, which shifts columns. So the check rejects only what is clearly wrong, for example a number from
the row of another model, and leaves unclear cases to the language model that judges the edge next.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator, Sequence
from enum import IntEnum

from ..contracts.documents import DocumentElement
from .names import is_mentioned, without_names

Row = list[str]

_CITATION = re.compile(r"\(?[^\W\d_][\w'-]* et al\W*(?:(?:19|20)\d\d[a-z]?)?\)?|\[[\d,\s-]+\]|\((?:19|20)\d\d[a-z]?\)")
_KIND = re.compile(r"\b(?:models?|networks?|scores?|datasets?)\b")
#: Values that stand in the same cell because the parser lost the columns, such as 'LLaVA 10.1 50.2'.
_VALUES = re.compile(r"(?<=\s)[-+\u00b1]?\d*\.\d+%?|(?<=\s)[-+]?\d+%|(?<=\s)\d+(?:\s+\d+)+(?=\s|$)")


class _Match(IntEnum):
    NONE = 0
    PART = 1  # the cell says more than the name, as 'LLaVA (fine-tuned)' does
    WHOLE = 2


def _match(names: Sequence[str], others: Sequence[str], cell: str) -> _Match:
    rest = without_names(others, cell)
    if not is_mentioned(names, rest):
        return _Match.NONE
    rest = without_names(names, rest)
    for pattern in (_CITATION, _VALUES, _KIND):
        rest = pattern.sub(" ", rest)
    return _Match.PART if re.search(r"[^\W_]|\+", rest) else _Match.WHOLE


def table_rows(element: DocumentElement) -> list[Row]:
    if element.table and element.table.is_structured:
        rows = [[""] * element.table.n_cols for _ in range(element.table.n_rows)]
        for cell in element.table.cells:
            rows[cell.row][cell.col] = cell.text
        return rows
    lines = [line for line in element.text.split("\n") if line.strip()]
    if any(" | " in line for line in lines):
        return [[cell.strip() for cell in line.split("|")] for line in lines]
    return [[cell for cell in re.split(r"\s{2,}", line.strip()) if cell] for line in lines]


class _Table:
    def __init__(self, rows: list[Row]) -> None:
        self.rows = rows
        self.width = max((len(row) for row in rows), default=0)
        self.has_numbers = [
            any(re.match(r"^\W*\d*\.?\d+\W*", cell) or _VALUES.search(cell) for cell in row) for row in rows
        ]

    def _is_full(self, i: int) -> bool:
        return len(self.rows[i]) == self.width and all(self.rows[i])

    def _labels(self, i: int) -> Iterator[str]:
        """The cells that name row ``i``: its own, the title line above it, and a label shared by several rows."""
        yield from self.rows[i]
        for above in range(i - 1, -1, -1):
            title = " ".join(self.rows[above]).strip()
            if sum(bool(cell) for cell in self.rows[above]) == 1 and not _VALUES.search(title):
                yield title
                break
        if not self._is_full(i):
            for above in range(i - 1, -1, -1):
                if self._is_full(above):
                    yield self.rows[above][0]
                    break

    def fits(self, names: Sequence[str], others: Sequence[str], i: int, j: int) -> bool:
        """False only when the names clearly belong to another row or another column."""
        labels = list(self._labels(i))
        match = {cell: _match(names, others, cell) for cell in {*labels, *(c for row in self.rows for c in row)}}
        # With a row 'LLaVA' in the table, the row 'LLaVA-Med' is not LLaVA's.
        best = max(match.values(), default=_Match.NONE)
        if best is _Match.NONE:  # printed nowhere, or only inside the longer name of something else
            return not any(is_mentioned(names, label) for label in labels)
        if any(match[label] is best for label in labels):
            return True
        elsewhere = [(k, m) for k, row in enumerate(self.rows) for m, cell in enumerate(row) if match[cell] is best]
        headers = [(k, m) for k, m in elsewhere if k < i and not self.has_numbers[k]]
        if headers:
            # Columns can be compared only when neither line has lost a cell.
            clear = [(k, m) for k, m in headers if self._is_full(k) and self._is_full(i)]
            return any(m == j for _, m in clear) or len(clear) < len(headers)
        return not any(self.has_numbers[k] for k, _ in elsewhere)


def in_line_with(
    element: DocumentElement,
    holds_number: Callable[[str], bool],
    groups: Sequence[tuple[Sequence[str], Sequence[str]]],
) -> bool:
    """Whether the number is in some cell that fits every group. Names found nowhere are not checked.

    A group is the names of one thing, and the longer names of other things that contain one of them.
    """
    table = _Table(table_rows(element))
    return any(
        all(table.fits(names, others, i, j) for names, others in groups)
        for i, row in enumerate(table.rows)
        for j, cell in enumerate(row)
        if holds_number(cell)
    )
