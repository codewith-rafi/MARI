"""Compare what a vision model says it read with the text printed in the PDF. No model is involved.

``matched`` means that the text gives this value for the thing the model named. ``mismatched`` means that it gives
another one. ``printed`` means that the value stands inside the figure, while nothing shows what it belongs to: it is no
confirmation. Everything else stays ``unchecked``: the rules prefer silence to a wrong verdict.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from ..contracts.documents import DocumentElement, ElementKind
from ..contracts.evidence import ReadingCheck, VisualReading, normalise_for_match
from ..contracts.labels import normalise_label
from .layout import grid_from_words
from .numbers import Number, numbers_in, relative_gap, same_number
from .outputs import SeenValue
from .pdf_text import PrintedWord, without_axis_ticks
from .sentences import references, split_sentences
from .statements import identity, results_in, stated_value, states_word, without_levels
from .tables import Cell, TableGrid

_BODY = frozenset({ElementKind.PARAGRAPH, ElementKind.LIST, ElementKind.FOOTNOTE})
#: An estimate from a bar or curve is contradicted only when the printed value is clearly elsewhere.
_ESTIMATE_GAP = 0.10
#: Units that change what a number means. A reading that adds one must find it in the table.
_SCALES = frozenset(["k", "K", "M", "B", "thousand", "million", "billion"])
_UNITS = _SCALES | {"ms", "s", "sec", "seconds", "min", "minutes", "h", "hours", "days", "MB", "GB", "TB", "mm", "cm"}
#: The label says that its numbers are percentages. '95% CI' and 'trained on 10%' do not.
_PERCENT_LABEL = re.compile(r"(?<![\d.])(?<!\d\s)%|\bpercent", re.IGNORECASE)


@dataclass(frozen=True)
class PaperText:
    """The printed text one figure or table can be compared with."""

    element: DocumentElement
    others: Sequence[DocumentElement] = ()
    words: Sequence[PrintedWord] = ()  # inside its region, upright


@dataclass(frozen=True)
class _Verdict:
    check: ReadingCheck
    element_id: str | None = None


_UNCHECKED = _Verdict(ReadingCheck.UNCHECKED)


def check_readings(values: Iterable[SeenValue], paper: PaperText) -> list[VisualReading]:
    checker = _Checker(paper)
    return [checker.reading(value) for value in values]


class _Checker:
    def __init__(self, paper: PaperText) -> None:
        self._element = paper.element
        self._grid = _grid(paper.element)
        self._layout = grid_from_words(paper.words) if paper.element.kind is ElementKind.TABLE else None
        self._notes = " ".join(part for part in (paper.element.caption, paper.element.footnote) if part)
        self._labels = [w.text for w in without_axis_ticks(list(paper.words))]
        self._figure_text = normalise_for_match(" ".join(w.text for w in paper.words))
        own_label = normalise_label(paper.element.label) if paper.element.label else None
        self._caption = split_sentences(paper.element.caption or "")
        self._citing: list[tuple[str, str]] = []
        self._body: list[tuple[str, str]] = []
        for other in paper.others:
            if other.kind in _BODY and other.element_id != paper.element.element_id:
                for sentence in split_sentences(other.text):
                    cites = own_label is not None and own_label in references(sentence)
                    (self._citing if cites else self._body).append((sentence, other.element_id))
        self._tables = [
            (grid, other.element_id)
            for other in paper.others
            if other.kind is ElementKind.TABLE
            and other.element_id != paper.element.element_id
            and (grid := _grid(other)) is not None
        ]

    def reading(self, seen: SeenValue) -> VisualReading:
        value = seen.value.strip()
        estimated = seen.source == "estimated"
        verdict = self._check(seen, value, estimated)
        return VisualReading(
            name=seen.name.strip() or "value",
            value=f"≈ {value.lstrip('≈~ ')}" if estimated else value,
            unit=seen.unit,
            check=verdict.check,
            matched_element_id=verdict.element_id,
        )

    def _check(self, seen: SeenValue, value: str, estimated: bool) -> _Verdict:
        numbers = numbers_in(without_levels(value))
        if not numbers:
            return self._check_words(seen, value)
        percent = bool(seen.unit and "%" in seen.unit)
        if self._element.kind is ElementKind.TABLE:
            return self._check_table(seen, numbers, percent)
        return self._check_figure(seen.name, numbers, percent, estimated)

    # --- Words ---

    def _check_words(self, seen: SeenValue, value: str) -> _Verdict:
        needle = normalise_for_match(value)
        if len(needle) < 2:
            return _UNCHECKED
        own = self._element.element_id
        if self._element.kind is ElementKind.TABLE:
            check = self._check_word_cell(seen, needle)
            return _UNCHECKED if check is ReadingCheck.UNCHECKED else _Verdict(check, own)
        pattern = re.compile(rf"(?<!\w){re.escape(needle)}(?!\w)")
        wanted = identity(seen.name)
        for sentence, element_id in [(sentence, own) for sentence in self._caption] + self._citing:
            if states_word(sentence, wanted, pattern):
                return _Verdict(ReadingCheck.MATCHED, element_id)
        return _Verdict(ReadingCheck.PRINTED, own) if pattern.search(self._figure_text) else _UNCHECKED

    def _check_word_cell(self, seen: SeenValue, needle: str) -> ReadingCheck:
        row, column = seen.row or "", seen.column or ""
        # Columns of words next to the row names count as names too, so the search starts right after the first column.
        cells = self._grid.find(row, column, 1) if self._grid else []
        texts = {normalise_for_match(cell.text) for cell in cells}
        if self._grid is None or len(texts) != 1:
            return ReadingCheck.UNCHECKED
        if needle in texts:
            return ReadingCheck.MATCHED
        # Other words can mean the same. Only a word that the column uses for something else is clearly wrong.
        used = {normalise_for_match(text) for text in self._grid.column_words(cells[0].column)}
        wrong = needle in used and self._grid.is_certain(row, column, 1)
        return ReadingCheck.MISMATCHED if wrong else ReadingCheck.UNCHECKED

    # --- Tables ---

    def _check_table(self, seen: SeenValue, numbers: list[Number], percent: bool) -> _Verdict:
        """Decided by the cell alone. That a number stands somewhere else in the table says nothing about this value."""
        verdicts = {self._check_cell(grid, seen, numbers, percent) for grid in (self._grid, self._layout) if grid}
        verdicts.discard(ReadingCheck.UNCHECKED)
        if len(verdicts) != 1:  # nothing found, or the parser and the page disagree
            return _UNCHECKED
        return _Verdict(verdicts.pop(), self._element.element_id)

    def _check_cell(self, grid: TableGrid, seen: SeenValue, numbers: list[Number], percent: bool) -> ReadingCheck:
        row, column = seen.row or "", seen.column or ""
        cells = [cell for cell in grid.find(row, column) if numbers_in(cell.text)]
        agrees = [self._agrees(cell, seen, numbers, percent) for cell in cells]
        if agrees and all(agrees):
            return ReadingCheck.MATCHED
        if agrees == [False] and grid.is_certain(row, column):
            return ReadingCheck.MISMATCHED
        return ReadingCheck.UNCHECKED

    def _agrees(self, cell: Cell, seen: SeenValue, read: list[Number], percent: bool) -> bool | None:
        """None when the numbers do not decide it, for example because the reading is a bound of the interval."""
        labels = f"{cell.row_name} {cell.column_name} {self._notes}"
        is_percent = bool(_PERCENT_LABEL.search(f"{cell.row_name} {cell.column_name}"))
        printed = numbers_in(without_levels(cell.text))
        unit = (seen.unit or "").strip()
        verdict = _same_in_order(read, printed, percent, is_percent)
        if verdict is not True and unit in _SCALES and len(read) == 1:
            # The unit was split off: 7 and 'B' for a printed '7B'.
            return _same_in_order(numbers_in(f"{seen.value.strip()}{unit}"), printed, False, is_percent) or None
        if verdict and unit in _UNITS and not re.search(rf"(?<![A-Za-z]){unit}(?![A-Za-z])", f"{cell.text} {labels}"):
            return None
        return verdict

    # --- Figures ---

    def _check_figure(self, name: str, numbers: list[Number], percent: bool, estimated: bool) -> _Verdict:
        own = self._element.element_id
        wanted = identity(name)
        about = [(sentence, own) for sentence in self._caption] + self._citing
        for sentence, element_id in about:
            if _states(sentence, wanted, numbers, percent):
                return _Verdict(ReadingCheck.MATCHED, element_id)
        contradiction = self._contradiction(about, wanted, numbers[0], percent, estimated)
        if contradiction is not None:
            return contradiction
        # Sentences and tables that do not mention the figure need a specific name and a distinctive number.
        if len(wanted) >= 2 and numbers[0].digits >= 2:
            for sentence, element_id in self._body:
                if _states(sentence, wanted, numbers, percent):
                    return _Verdict(ReadingCheck.MATCHED, element_id)
            for grid, element_id in self._tables:
                cells = [c for c in grid.cells() if identity(f"{c.row_name} {c.column_name}") == wanted]
                same = [
                    _same_in_order(numbers, numbers_in(c.text), percent, bool(_PERCENT_LABEL.search(c.column_name)))
                    for c in cells
                ]
                if same and all(same):
                    return _Verdict(ReadingCheck.MATCHED, element_id)
        if not estimated and numbers[0].digits >= 2 and self._is_on_figure(numbers):
            return _Verdict(ReadingCheck.PRINTED, own)
        return _UNCHECKED

    def _is_on_figure(self, numbers: list[Number]) -> bool:
        """The same digits stand in the figure as text, and not only as part of an axis scale."""
        printed = [number for label in self._labels for number in numbers_in(label)]
        return all(any(n.value == p.value and n.decimals == p.decimals for p in printed) for n in numbers)

    def _contradiction(
        self, about: list[tuple[str, str]], wanted: frozenset[str], read: Number, percent: bool, estimated: bool
    ) -> _Verdict | None:
        """Only a sentence about this very figure that names the same thing and gives exactly one number."""
        if len(wanted) < 2:
            return None
        for sentence, element_id in about:
            statement = stated_value(sentence, wanted)
            if statement is None or len(results_in(sentence)) != 1:
                continue
            printed = statement.value
            scale = 100 if (percent or read.percent) != printed.percent and abs(printed.value) <= 1 else 1
            if printed.percent and not (percent or read.percent) and abs(read.value) <= 1:
                gap = relative_gap(read.value * 100, printed.value)
            else:
                gap = relative_gap(read.value, printed.value * scale)
            if gap > (_ESTIMATE_GAP if estimated else 0):
                return _Verdict(ReadingCheck.MISMATCHED, element_id)
        return None


def _grid(element: DocumentElement) -> TableGrid | None:
    return TableGrid(element.table) if element.table and element.table.is_structured else None


def _states(sentence: str, wanted: frozenset[str], read: list[Number], percent: bool) -> bool:
    statement = stated_value(sentence, wanted)
    return statement is not None and _same_in_order(read, [statement.value, *statement.also], percent, False) is True


def _same_in_order(read: Sequence[Number], printed: Sequence[Number], percent: bool, is_percent: bool) -> bool | None:
    """Whether the reading repeats the printed numbers from the first one on. None when it may be right after all."""
    if not read or not printed:
        return None

    def same(a: Number, b: Number) -> bool:
        return same_number(a, b, percent_unit=percent, percent_context=is_percent)

    pairs = list(zip(read, printed, strict=False))
    if all(same(a, b) for a, b in pairs):
        return True if len(read) <= len(printed) else None  # the rest of the reading is not in this cell
    if all(same(a, b) or a.value in (b.value, b.value * 100, b.value / 100) for a, b in pairs):
        return None  # the digits are right, and the unit is not
    if len(read) == 1 and any(same(read[0], b) for b in printed[1:]):
        return None  # a bound or a standard deviation, given as if it were the value
    return False
