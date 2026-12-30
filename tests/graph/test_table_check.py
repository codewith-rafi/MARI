"""Shapes taken from tables in the corpus."""

from __future__ import annotations

import pytest

from mari.contracts.documents import DocumentElement, ElementKind, TableCell, TableData
from mari.graph.table_check import in_line_with

from .helpers import REGION

PLAIN = "Model | BLEU4 | ROUGE-L\nR2Gen | 0.10 | 0.27\nRadWriter | 0.13 | 0.30"
SECTIONS = "Model | BLEU4 | ROUGE-L\nMIMIC-CXR\nRadWriter | 0.13 | 0.30\nOpen-i\nRadWriter | 0.15 | 0.33"
SHARED_LABEL = (
    "Model | Metric | Zero | Three\nGPT-4V | Accuracy | 0.617 | 0.667\n"
    "Lower CI | 0.5 | 0.55\nkNN | Accuracy | 0.3 | 0.4"
)
SHIFTED = "Setting | Group | Precision | Recall\nSelection | All | 0.37 | 0.43\nRelevant | 0.41 | 0.40"
SPACES = "Model        AUROC   AUPRC\nSybil        0.875   0.176\nLungNet      0.774   0.500"


def table(text: str, cells: bool = False) -> DocumentElement:
    data = None
    if cells:
        rows = [line.split(" | ") for line in text.split("\n")]
        found = [TableCell(row=r, col=c, text=t) for r, row in enumerate(rows) for c, t in enumerate(row)]
        data = TableData(n_rows=len(rows), n_cols=max(map(len, rows)), cells=found)
    return DocumentElement(
        element_id="PMC1-tab-1", paper_id="PMC1", kind=ElementKind.TABLE, order=0, region=REGION, text=text, table=data
    )


@pytest.mark.parametrize("cells", [True, False])
@pytest.mark.parametrize(
    ("text", "number", "names", "expected"),
    [
        (PLAIN, "0.13", [["RadWriter"], ["BLEU-4"]], True),
        (PLAIN, "0.10", [["RadWriter"], ["BLEU-4"]], False),
        (PLAIN, "0.30", [["RadWriter"], ["BLEU-4"]], False),
        (PLAIN, "0.13", [["RadWriter"], ["METEOR"]], True),  # not in the table, so left to the model
        (SECTIONS, "0.13", [["RadWriter"], ["MIMIC-CXR"]], True),
        (SHARED_LABEL, "0.55", [["GPT-4V"]], True),
        (SHARED_LABEL, "0.3", [["GPT-4V"]], False),
        (SHIFTED, "0.41", [["Relevant"], ["Precision"]], True),  # a cell is missing, so columns cannot be compared
        (SPACES, "0.875", [["Sybil"], ["AUROC"]], True),
        (SPACES, "0.875", [["LungNet"], ["AUROC"]], False),
    ],
)
def test_real_table_shapes(cells: bool, text: str, number: str, names: list[list[str]], expected: bool) -> None:
    assert (
        in_line_with(
            table(text, cells and text != SPACES), lambda cell: cell.strip() == number, [(n, []) for n in names]
        )
        is expected
    )


SIMILAR = "Model | F1 | Macro F1\nLLaVA [7] | 0.50 | 0.40\nLLaVA-Med | 0.81 | 0.71\nGPT-4 Turbo | 0.66 | 0.56"


@pytest.mark.parametrize("cells", [True, False])
@pytest.mark.parametrize(
    ("number", "names", "longer", "expected"),
    [
        ("0.50", "LLaVA", [], True),
        ("0.81", "LLaVA", [], False),
        ("0.81", "LLaVA-Med", [], True),
        ("0.71", "F1", [], False),
        ("0.71", "Macro F1", [], True),
        ("0.66", "GPT-4", [], True),  # there is no better row, so left to the model
        ("0.66", "GPT-4", ["GPT-4 Turbo"], False),
    ],
)
def test_the_longer_name_owns_its_row(cells: bool, number: str, names: str, longer: list[str], expected: bool) -> None:
    found = in_line_with(table(SIMILAR, cells), lambda cell: cell.strip() == number, [([names], longer)])
    assert found is expected


def test_values_run_into_the_name_do_not_hide_it() -> None:
    lines = table("Model BLEU Accuracy\nLLaVA 10.1 50.2\nLLaVA-Med 20.7 81.3")
    assert in_line_with(lines, lambda cell: "50.2" in cell, [(["LLaVA"], [])])
    assert not in_line_with(lines, lambda cell: "81.3" in cell, [(["LLaVA"], [])])
