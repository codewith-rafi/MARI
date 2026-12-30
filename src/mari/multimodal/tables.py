"""Tables as grids: which row and column a number belongs to, written so that a language model can follow it."""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from ..contracts.documents import TableData
from .numbers import numbers_in
from .sentences import word_set

_MAX_HEADER_ROWS = 3


#: Words that a reader may add to a printed name without meaning something else.
_ADDED = word_set(
    "% score scores value values mean average avg median std sd ci 95 95% model models method methods ours "
    "metric metrics row column higher lower better is the a an of in on for by and at"
)


def name_words(text: str) -> frozenset[str]:
    """Words that identify a row, column or series. 'LLaVA-Med (7B)' gives llava, med and 7b."""
    folded = re.sub(r"[^\w.%@]+", " ", text.casefold()).split()
    return frozenset(word.strip(".") for word in folded if word.strip("._"))


def _unique(parts: Iterable[str]) -> str:
    return " > ".join(dict.fromkeys(part for part in parts if part))


@dataclass(frozen=True)
class Cell:
    row: int
    column: int
    text: str
    row_name: str
    column_name: str


class TableGrid:
    def __init__(self, table: TableData) -> None:
        if not table.is_structured:
            raise ValueError("the parser did not recover the cells of this table")
        self.rows = [[""] * table.n_cols for _ in range(table.n_rows)]
        flagged = [[False] * table.n_cols for _ in range(table.n_rows)]
        for cell in table.cells:
            text = " ".join(cell.text.split())
            # A merged cell applies to everything it spans, so it is repeated in each position.
            for row in range(cell.row, cell.row + cell.row_span):
                for column in range(cell.col, cell.col + cell.col_span):
                    self.rows[row][column] = text
                    flagged[row][column] = cell.is_header
        self.header_rows = self._count_header_rows(flagged)
        self.label_columns = self._count_label_columns()
        self._groups = self._find_groups()
        labels = [self.column_name(column) for column in range(table.n_cols)]
        # Not the names of rows: they are what a longer name could be confused with.
        self._heading_words = frozenset(word for text in [*labels, *self._groups.values()] for word in name_words(text))

    def _count_header_rows(self, flagged: list[list[bool]]) -> int:
        def is_header(row: int) -> bool:
            filled = [column for column, text in enumerate(self.rows[row]) if text]
            return bool(filled) and all(flagged[row][column] for column in filled) and not holds_results(self.rows[row])

        count = 0
        while count < len(self.rows) - 1 and is_header(count):
            count += 1
        if count:
            return count
        # Nothing is marked. Header rows are the rows above the first one with a number outside its first column.
        for row, texts in enumerate(self.rows[: _MAX_HEADER_ROWS + 1]):
            if any(is_value(text) for text in texts[1:]):
                if row == 0 and holds_results(texts):
                    return 0  # the header was cut off, so the first row of results must not name the columns
                return max(row, 1) if len(self.rows) > 1 else 0
        return 1 if len(self.rows) > 1 else 0

    def _count_label_columns(self) -> int:
        """Leading columns that hold names. A column counts as values when most of its filled cells are numbers."""
        body = self.rows[self.header_rows :]
        width = len(self.rows[0]) if self.rows else 0
        for column in range(width):
            filled = [row[column] for row in body if row[column]]
            if filled and sum(map(is_value, filled)) * 2 > len(filled):
                return max(column, 1)
        return 1 if width else 0

    def _find_groups(self) -> dict[int, str]:
        """Rows such as 'External test set' that stretch across the table and name the rows below them."""
        groups: dict[int, str] = {}
        current = ""
        for row in range(self.header_rows, len(self.rows)):
            filled = {text for text in self.rows[row] if text}
            is_group = len(self.rows[row]) > 1 and len(filled) == 1 and not is_value(next(iter(filled)))
            if is_group:
                current = next(iter(filled))
            groups[row] = "" if is_group else current
        return groups

    def column_name(self, column: int) -> str:
        return _unique(self.rows[row][column] for row in range(self.header_rows))

    def row_name(self, row: int) -> str:
        return _unique([self._groups.get(row, ""), *self.rows[row][: self.label_columns]])

    def cells(self, first_column: int | None = None) -> list[Cell]:
        """Filled body cells, to the right of the row labels unless another first column is given."""
        first_column = self.label_columns if first_column is None else first_column
        return [
            Cell(row, column, text, self.row_name(row), self.column_name(column))
            for row in range(self.header_rows, len(self.rows))
            for column, text in enumerate(self.rows[row])
            if text and column >= first_column
        ]

    def find(self, row: str, column: str, first_column: int | None = None) -> list[Cell]:
        """Cells at a named row and column. Several when the names do not decide between them."""
        first_column = self.label_columns if first_column is None else first_column
        rows = self._closest(row, {r: self.row_name(r) for r in range(self.header_rows, len(self.rows))})
        columns = self._closest(column, {c: self.column_name(c) for c in range(first_column, len(self.rows[0]))})
        return [cell for cell in self.cells(first_column) if cell.row in rows and cell.column in columns]

    def is_certain(self, row: str, column: str, first_column: int | None = None) -> bool:
        """Whether the names lead to exactly one cell. Otherwise ``find`` may have settled for a similar one.

        The names must be printed completely, and the row label itself must be unique: several rows called "Without"
        are told apart only by a group label, which is easily attached to the wrong rows.
        """
        cells = self.find(row, column, first_column)
        if len(cells) != 1 or not name_words(row) <= name_words(cells[0].row_name):
            return False
        labels = [_unique(texts[: self.label_columns]) for texts in self.rows[self.header_rows :]]
        return (
            name_words(column) <= name_words(cells[0].column_name)
            and labels.count(labels[cells[0].row - self.header_rows]) == 1
        )

    def column_words(self, column: int) -> set[str]:
        """The texts in the body of one column, for example the yes and no of 'External test set'."""
        return {row[column] for row in self.rows[self.header_rows :] if row[column]}

    def _closest(self, name: str, candidates: dict[int, str]) -> set[int]:
        """Every wanted word must be present. Among those, the names with the fewest extra words win."""
        wanted = name_words(name)
        if not wanted:
            return set()
        extra = {
            key: len(name_words(text) - wanted)
            for key, text in candidates.items()
            if wanted <= name_words(text) and not _is_other_name(wanted, text)
        }
        if not extra:
            # The reader may have added a unit or a heading from elsewhere in the table. Accept a printed name that it
            # contains completely. A word that the table does not have, as in 'GPT-4 Turbo', names something else.
            known = _ADDED | self._heading_words
            covered = {key: len(name_words(text)) for key, text in candidates.items() if name_words(text)}
            covered = {
                key: n
                for key, n in covered.items()
                if name_words(candidates[key]) < wanted and wanted - name_words(candidates[key]) <= known
            }
            most = max(covered.values(), default=0)
            return {key for key, n in covered.items() if n == most and n * 2 >= len(wanted)}
        fewest = min(extra.values())
        return {key for key, n in extra.items() if n == fewest}

    def to_text(self, max_chars: int = 24_000) -> str:
        """Markdown with one combined header line. Long tables are cut at a row boundary, and say so."""
        width = len(self.rows[0]) if self.rows else 0
        names = [self.column_name(column) or f"column {column + 1}" for column in range(width)]
        lines = ["| " + " | ".join(map(_escape, names)) + " |", "|" + "---|" * width]
        used = sum(map(len, lines))
        for index, row in enumerate(self.rows[self.header_rows :]):
            line = "| " + " | ".join(map(_escape, row)) + " |"
            if used + len(line) > max_chars:
                lines.append(f"({len(self.rows) - self.header_rows - index} more rows are not shown)")
                break
            lines.append(line)
            used += len(line) + 1
        return "\n".join(lines)


def holds_results(row: Sequence[str]) -> bool:
    """Whether a row is data and not a header: two or more decimal numbers. No header in the corpus looks like that."""
    values = [cell for cell in row[1:] if is_value(cell) and any(n.decimals > 0 for n in numbers_in(cell))]
    return len(values) >= 2


def is_unclosed(text: str) -> bool:
    return text.count("(") > text.count(")") or text.count("[") > text.count("]")


def is_value(text: str) -> bool:
    """'0.81 ± 0.02', '85.3%' and '-' are values. 'ResNet-50' and 'Fold 2' are names."""
    if text in {"-", "–", "—", "N/A", "n/a", "NA", "NR"}:
        return True
    letters = sum(character.isalpha() for character in re.sub(r"\b(CI|p|M|K|B|ms|s|GB)\b", "", text))
    return bool(numbers_in(text)) and letters == 0


def _is_other_name(wanted: frozenset[str], printed: str) -> bool:
    """'LLaVA' is not 'LLaVA-Med'. A part of a printed name that is used at all must be used completely.

    Remarks in brackets, such as '(95% CI)', can be left out, and so can whole parts such as the name of a group.
    """
    for part in re.sub(r"[(\[][^)\]]*[)\]]?", " ", printed).split(" > "):
        words = name_words(part)
        if words & wanted and not words - _ADDED <= wanted:
            return True
    return False


def _escape(text: str) -> str:
    return text.replace("|", "\\|")
