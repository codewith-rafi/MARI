from __future__ import annotations

from pathlib import Path

from mari.contracts.base import BBox
from mari.contracts.documents import DocumentElement, ElementKind, PageRegion, TableCell, TableData

FULL = PageRegion(page=1, bbox=BBox(x0=0, y0=0, x1=1, y1=1))


def paragraph(text: str, number: int = 1, paper: str = "PMC1") -> DocumentElement:
    return DocumentElement(
        element_id=f"{paper}-p001-b{number:03d}",
        paper_id=paper,
        kind=ElementKind.PARAGRAPH,
        order=number,
        region=FULL,
        text=text,
    )


def figure(caption: str, number: int = 1, paper: str = "PMC1", image: str | None = None) -> DocumentElement:
    return DocumentElement(
        element_id=f"{paper}-fig-{number}",
        paper_id=paper,
        kind=ElementKind.FIGURE,
        order=100 + number,
        region=FULL,
        label=f"Figure {number}",
        caption=caption,
        image_path=image,
    )


def table_data(rows: list[list[str]], header_rows: int = 1) -> TableData:
    cells = [
        TableCell(row=r, col=c, text=text, is_header=r < header_rows)
        for r, row in enumerate(rows)
        for c, text in enumerate(row)
    ]
    return TableData(n_rows=len(rows), n_cols=len(rows[0]), cells=cells)


def table(data: TableData | None, caption: str = "Table 1. Results.", number: int = 1, **fields) -> DocumentElement:
    return DocumentElement(
        element_id=f"PMC1-tab-{number}",
        paper_id="PMC1",
        kind=ElementKind.TABLE,
        order=200 + number,
        region=FULL,
        label=f"Table {number}",
        caption=caption,
        table=data,
        **fields,
    )


def picture(path: Path, size: tuple[int, int] = (64, 48), color: str = "red") -> Path:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path)
    return path
