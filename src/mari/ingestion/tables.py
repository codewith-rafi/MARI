"""Turn the HTML tables that MinerU's model tiers return into cells."""

from __future__ import annotations

from html.parser import HTMLParser

from ..contracts.documents import TableCell, TableData

_MAX_SPAN = 200


class _TableReader(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.rows: list[list[tuple[str, int, int, bool]]] = []
        self._text: list[str] | None = None
        self._spans = (1, 1)
        self._header = False
        self._in_head = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "thead":
            self._in_head = True
        elif tag == "tr":
            self._close_cell()
            self.rows.append([])
        elif tag in ("td", "th"):
            self._close_cell()
            if not self.rows:
                self.rows.append([])
            values = dict(attrs)
            self._spans = (self._span(values.get("rowspan")), self._span(values.get("colspan")))
            self._header = tag == "th" or self._in_head
            self._text = []
        elif tag == "br" and self._text is not None:
            self._text.append(" ")

    def handle_endtag(self, tag: str) -> None:
        if tag == "thead":
            self._in_head = False
        if tag in ("td", "th", "tr", "table"):
            self._close_cell()

    def handle_data(self, data: str) -> None:
        if self._text is not None:
            self._text.append(data)

    @staticmethod
    def _span(value: str | None) -> int:
        return min(max(int(value), 1), _MAX_SPAN) if value and value.isdigit() else 1

    def _close_cell(self) -> None:
        if self._text is not None:
            text = " ".join("".join(self._text).split())
            self.rows[-1].append((text, *self._spans, self._header))
            self._text = None


def parse_html_table(html: str) -> TableData | None:
    """Return the grid, or None when ``html`` holds no table."""
    if "<t" not in html.lower():
        return None
    reader = _TableReader()
    reader.feed(html)
    reader.close()
    rows = [row for row in reader.rows if row]
    if not rows:
        return None
    taken: set[tuple[int, int]] = set()
    cells: list[TableCell] = []
    for r, row in enumerate(rows):
        c = 0
        for text, row_span, col_span, header in row:
            while (r, c) in taken:
                c += 1
            row_span = min(row_span, len(rows) - r)
            cells.append(TableCell(row=r, col=c, text=text, row_span=row_span, col_span=col_span, is_header=header))
            taken |= {(r + i, c + j) for i in range(row_span) for j in range(col_span)}
            c += col_span
    if not any(cell.is_header for cell in cells):
        depth = max((cell.row_span for cell in cells if cell.row == 0), default=1)
        for cell in cells:
            cell.is_header = cell.row < depth
    return TableData(n_rows=len(rows), n_cols=max(c for _, c in taken) + 1, cells=cells, html=html)


def table_to_text(table: TableData) -> str:
    """One line per row, cells separated by ' | '. A cell that spans rows is written once, where it starts."""
    lines = []
    for r in range(table.n_rows):
        row = sorted((cell for cell in table.cells if cell.row == r), key=lambda cell: cell.col)
        if any(cell.text for cell in row):
            lines.append(" | ".join(cell.text for cell in row))
    return "\n".join(lines)
