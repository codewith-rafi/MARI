from __future__ import annotations

import pymupdf
import pytest

from mari.contracts.documents import TableCell, TableData
from mari.contracts.evidence import ReadingCheck
from mari.multimodal.checking import PaperText, check_readings
from mari.multimodal.compare_search import citing_queries
from mari.multimodal.images import load_rgb, upright
from mari.multimodal.numbers import numbers_in, same_number
from mari.multimodal.outputs import SeenValue
from mari.multimodal.pdf_text import PrintedWord, make_upright, turned_by, without_axis_ticks, words_in_region
from mari.multimodal.tables import TableGrid

from .helpers import FULL, figure, paragraph, table, table_data


def seen(name: str, value: str, source: str = "printed", **fields) -> SeenValue:
    return SeenValue(name=name, value=value, source=source, **fields)


def check(value: SeenValue, element, *others, words=()) -> tuple[str, str | None]:
    reading = check_readings([value], PaperText(element, others, words))[0]
    return reading.check.value, reading.matched_element_id


# --- Numbers ---


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("0.81 ± 0.02", ["0.81", "0.02"]),
        ("0.85 (0.81-0.89)", ["0.85", "0.81", "0.89"]),
        ("0.85 (0.81–0.89)", ["0.85", "0.81", "0.89"]),
        ("dropped by -3.2 points", ["-3.2"]),
        ("377,110 images and .912", ["377110", "0.912"]),
        ("AUC 0·91", ["0.91"]),
        ("ResNet-50 and ViT-B/16", []),
        ("152 k reports, 2.3k more, 1.2 million", ["152", "2300", "1200000"]),
        ("GPT-4o v1.2.3", []),
    ],
)
def test_numbers_in(text, expected):
    assert [str(n.value.normalize().__format__("f")) for n in numbers_in(text)] == expected


@pytest.mark.parametrize(
    ("read", "printed", "equal"),
    [
        ("0.81", "0.81", True),
        ("0.810", "0.81", True),
        ("0.81", "0.812", True),
        ("0.82", "0.812", False),
        ("81%", "0.81", True),
        ("0.812", "81.2%", True),
        ("81.2", "0.812", False),
        ("0.5%", "0.50", False),
        ("1", "0.95", False),
        ("0.8", "0.81", False),
        ("62.4", "62.5", False),
    ],
)
def test_same_number(read, printed, equal):
    assert same_number(numbers_in(read)[0], numbers_in(printed)[0]) is equal


# --- Table grids ---


@pytest.fixture
def merged() -> TableData:
    """Two header rows with merged cells, and a row that names a group."""
    texts = [
        (0, 0, "Model", 2, 1),
        (0, 1, "Internal", 1, 2),
        (0, 3, "External", 1, 2),
        (1, 1, "AUROC", 1, 1),
        (1, 2, "F1", 1, 1),
        (1, 3, "AUROC", 1, 1),
        (1, 4, "F1", 1, 1),
        (2, 0, "Zero-shot", 1, 5),
        (3, 0, "LLaVA-Med", 1, 1),
        (3, 1, "0.71", 1, 1),
        (3, 2, "0.60", 1, 1),
        (3, 3, "0.66", 1, 1),
        (3, 4, "0.51", 1, 1),
        (4, 0, "Fine-tuned", 1, 5),
        (5, 0, "LLaVA-Med", 1, 1),
        (5, 1, "0.88", 1, 1),
        (5, 2, "0.79", 1, 1),
        (5, 3, "0.80", 1, 1),
        (5, 4, "-", 1, 1),
    ]
    return TableData(
        n_rows=6,
        n_cols=5,
        cells=[TableCell(row=r, col=c, text=t, row_span=rs, col_span=cs, is_header=r < 2) for r, c, t, rs, cs in texts],
    )


def test_merged_headers_and_groups(merged):
    grid = TableGrid(merged)
    assert grid.header_rows == 2
    assert grid.column_name(3) == "External > AUROC"
    assert grid.row_name(5) == "Fine-tuned > LLaVA-Med"
    assert [c.text for c in grid.find("Fine-tuned LLaVA-Med", "External AUROC")] == ["0.80"]
    assert {c.text for c in grid.find("LLaVA-Med", "External AUROC")} == {"0.66", "0.80"}
    assert "| Model | Internal > AUROC | Internal > F1 | External > AUROC | External > F1 |" in grid.to_text()


def test_header_is_found_when_the_parser_marks_none():
    grid = TableGrid(table_data([["Model", "AUROC"], ["CheXagent", "0.81"], ["ResNet-50", "0.77"]], header_rows=0))
    assert (grid.header_rows, grid.label_columns) == (1, 1)
    assert grid.find("ResNet-50", "AUROC")[0].text == "0.77"


def test_two_label_columns():
    rows = [["Dataset", "Model", "Dice"], ["Fold 1", "XBusNet", "0.87"], ["Fold 2", "XBusNet", "0.85"]]
    grid = TableGrid(table_data(rows))
    assert grid.label_columns == 2
    assert grid.find("Fold 2", "Dice")[0].text == "0.85"


def test_long_tables_say_that_they_are_cut():
    grid = TableGrid(table_data([["Model", "F1"], *[[f"model {n}", "0.5"] for n in range(100)]]))
    text = grid.to_text(max_chars=400)
    assert len(text) < 450
    assert "more rows are not shown" in text


# --- Checks against printed text ---


def test_table_value_in_its_own_cell(merged):
    element = table(merged)
    good = seen("x", "0.80", row="Fine-tuned > LLaVA-Med", column="External > AUROC")
    wrong_cell = seen("x", "0.88", row="Fine-tuned > LLaVA-Med", column="External > AUROC")
    unclear = seen("x", "0.99", row="LLaVA-Med", column="External > AUROC")
    unknown = seen("x", "0.80", row="GPT-4V", column="Specificity")
    assert check(good, element) == ("matched", "PMC1-tab-1")
    # Two rows are called LLaVA-Med, so the checker does not claim to know which one was meant.
    assert check(wrong_cell, element)[0] == "unchecked"
    single = table(table_data([["Model", "AUROC"], ["CheXagent", "0.81"], ["LLaVA-Med", "0.88"]]))
    assert check(seen("x", "0.88", row="CheXagent", column="AUROC"), single) == ("mismatched", "PMC1-tab-1")
    assert check(unclear, element)[0] == "unchecked"
    assert check(unknown, element)[0] == "unchecked"


LAYOUT = [
    (40, 40, "Model"), (150, 30, "Internal"), (250, 30, "External"),
    (150, 45, "AUROC"), (250, 45, "AUROC"),
    (40, 70, "CheXagent"), (150, 70, "0.812 (0.79,"), (250, 70, "0.755"),
    (150, 80, "0.83)"),
    (40, 100, "LLaVA-Med"), (150, 100, "0.640"),
]  # fmt: skip


def layout_words(path, rotation: int = 0):
    document = pymupdf.open()
    page = document.new_page(width=400, height=400)
    for x, y, text in LAYOUT:
        point = (x, y) if rotation == 0 else (y, 390 - x)
        page.insert_text(point, text, fontsize=9, rotate=rotation)
    document.save(path)
    return make_upright(words_in_region(path, FULL), turned_by(path, FULL))


@pytest.mark.parametrize("rotation", [0, 90])
def test_table_without_cells_is_read_from_the_page(tmp_path, rotation):
    words = layout_words(tmp_path / "a.pdf", rotation)
    element = table(None, text="Model | AUROC | AUROC\nCheXagent | 0.812 | 0.755\nLLaVA-Med | 0.640")

    def verdict(value: str, row: str, column: str) -> str:
        return check(seen("x", value, row=row, column=column), element, words=words)[0]

    assert verdict("0.755", "CheXagent", "External > AUROC") == "matched"
    assert verdict("0.812 (0.79, 0.83)", "CheXagent", "Internal > AUROC") == "matched"
    assert verdict("0.812", "CheXagent", "External > AUROC") == "mismatched"
    assert verdict("0.640", "CheXagent", "Internal > AUROC") == "mismatched"
    assert verdict("0.640", "CheXagent", "AUROC") == "unchecked"
    assert verdict("0.640", "LLaVA-Med", "External > AUROC") == "unchecked"


def test_a_number_somewhere_in_the_table_confirms_nothing():
    element = table(None, text="Model | AUROC\nCheXagent | 0.812")
    assert check(seen("CheXagent", "0.812", row="CheXagent", column="AUROC"), element)[0] == "unchecked"


def test_repeated_row_labels_are_never_called_wrong():
    rows = [["Model", "F1"], ["A", ""], ["Without", "0.50"], ["B", ""], ["Without", "0.60"]]
    element = table(table_data(rows))
    assert check(seen("x", "0.70", row="A > Without", column="F1"), element)[0] == "unchecked"


def test_parser_and_page_must_not_disagree(tmp_path):
    words = layout_words(tmp_path / "a.pdf")
    shifted = table(table_data([["Model", "External AUROC"], ["CheXagent", "0.812"]]))
    value = seen("x", "0.812", row="CheXagent", column="External AUROC")
    assert check(value, shifted)[0] == "matched"
    assert check(value, shifted, words=words)[0] == "unchecked"


def test_figure_value_in_caption_citing_sentence_and_table():
    element = figure("Fig. 1 Accuracy of all models. CheXagent reached an accuracy of 0.71.")
    citing = paragraph("As shown in Fig. 1, LLaVA-Med achieved an accuracy of 64.2%. The task is hard.", 1)
    results = table(table_data([["Model", "Accuracy"], ["GPT-4V", "0.553"]]), number=2)
    assert check(seen("CheXagent accuracy", "0.71"), element, citing) == ("matched", "PMC1-fig-1")
    assert check(seen("LLaVA-Med accuracy", "0.642"), element, citing) == ("matched", "PMC1-p001-b001")
    assert check(seen("GPT-4V accuracy", "0.553"), element, citing, results) == ("matched", "PMC1-tab-2")


def test_figure_value_contradicted_by_the_sentence_about_it():
    element = figure("Fig. 1 Accuracy of all models.")
    citing = paragraph("In Figure 1, the accuracy of LLaVA-Med was 64.2%.")
    other_figure = paragraph("In Figure 2, the accuracy of LLaVA-Med was 64.2%.")
    assert check(seen("LLaVA-Med accuracy", "71.0", unit="%"), element, citing)[0] == "mismatched"
    assert check(seen("LLaVA-Med accuracy", "0.63", "estimated"), element, citing)[0] == "unchecked"
    assert check(seen("LLaVA-Med accuracy", "0.80", "estimated"), element, citing)[0] == "mismatched"
    assert check(seen("LLaVA-Med accuracy", "71.0", unit="%"), element, other_figure)[0] == "unchecked"


def test_common_numbers_elsewhere_do_not_confirm_anything():
    element = figure("Fig. 1 Accuracy.")
    noise = paragraph("We trained for 5 epochs with a batch size of 0.71 and 2023 images.")
    assert check(seen("CheXagent accuracy", "0.71"), element, noise)[0] == "unchecked"
    assert check(seen("epochs", "5"), element, noise)[0] == "unchecked"


def test_estimates_are_marked_as_such():
    reading = check_readings([seen("A", "0.8", "estimated")], PaperText(figure("Fig. 1 Scores.")))[0]
    assert reading.value == "≈ 0.8"
    assert reading.check is ReadingCheck.UNCHECKED


def test_words_are_matched_whole():
    element = figure("Fig. 1 The encoder is a ViT-B/16.")
    assert check(seen("encoder", "ViT-B/16"), element)[0] == "matched"
    assert check(seen("encoder", "ViT-B/1"), element)[0] == "unchecked"


EXTERNAL = table_data(
    [["Model", "Pretrained", "AUROC", "Notes"], ["A", "No", "0.81 (0.79-0.83)", "ours"], ["B", "Yes", "0.90", "x"]]
)


def test_a_word_in_a_table_is_compared_with_its_own_cell():
    element = table(EXTERNAL)
    assert check(seen("x", "No", row="A", column="Pretrained"), element) == ("matched", "PMC1-tab-1")
    assert check(seen("x", "Yes", row="A", column="Pretrained"), element)[0] == "mismatched"
    # Other wording can mean the same, so it is not called wrong.
    assert check(seen("x", "not used", row="A", column="Pretrained"), element)[0] == "unchecked"
    assert check(seen("x", "Yes"), element)[0] == "unchecked"


@pytest.mark.parametrize(
    ("value", "unit", "expected"),
    [
        ("0.81", None, "matched"),
        ("0.81 (0.79, 0.83)", None, "matched"),
        ("0.81 (95% CI 0.79-0.83)", None, "matched"),
        ("81", "%", "matched"),
        ("0.79", None, "unchecked"),  # a bound of the interval
        ("0.81", "%", "unchecked"),
        ("0.81", "ms", "unchecked"),
        ("0.81 (0.79, 0.88)", None, "mismatched"),
        ("-0.81", None, "mismatched"),
    ],
)
def test_order_and_unit_of_numbers_in_a_cell(value, unit, expected):
    assert check(seen("x", value, row="A", column="AUROC", unit=unit), table(EXTERNAL))[0] == expected


def test_units_that_belong_to_the_table():
    element = table(table_data([["Model", "Error (%)", "Size"], ["A", "0.50", "7B"], ["B", "0.75", "13B"]]))
    assert check(seen("x", "0.50", row="A", column="Error (%)", unit="%"), element)[0] == "matched"
    assert check(seen("x", "7", row="A", column="Size", unit="B"), element)[0] == "matched"
    assert check(seen("x", "7", row="A", column="Size", unit="M"), element)[0] == "unchecked"


def test_a_similar_name_is_not_the_same_row():
    element = table(table_data([["Model", "AUROC (95% CI)"], ["LLaVA-Med", "0.81"], ["GPT-4 (ours)", "0.77"]]))
    assert check(seen("x", "0.81", row="LLaVA-Med", column="AUROC"), element)[0] == "matched"
    assert check(seen("x", "0.77", row="GPT-4", column="AUROC"), element)[0] == "matched"
    assert check(seen("x", "0.81", row="LLaVA", column="AUROC"), element)[0] == "unchecked"
    assert check(seen("x", "0.77", row="GPT-4 Turbo", column="AUROC"), element)[0] == "unchecked"


def test_an_interval_on_two_lines_is_read_completely(tmp_path):
    words = layout_words(tmp_path / "a.pdf")
    wrong_bound = seen("x", "0.812 (0.79, 0.88)", row="CheXagent", column="Internal > AUROC")
    assert check(wrong_bound, table(None, text="..."), words=words)[0] == "mismatched"


SITES = (
    "Fig. 1 ROC curves. The ensemble achieved AUCs of 0.90 (95% CI: 0.86, 0.93) at Bedford, 0.87 (95% CI: 0.83, 0.90) "
    "at Norwich, and 0.85 (95% CI: 0.81, 0.89) at Yeovil."
)


@pytest.mark.parametrize(
    ("caption", "name", "value", "expected"),
    [
        (SITES, "Yeovil AUC", "0.85", "matched"),
        (SITES, "Bedford, AUC", "0.90 (95% CI 0.86-0.93)", "matched"),
        (SITES, "Yeovil AUC", "0.90", "unchecked"),
        (SITES, "Yeovil sensitivity", "0.85", "unchecked"),
        ("Fig. 1 LLaVA-Med had an accuracy of 0.71.", "LLaVA accuracy", "0.71", "unchecked"),
        ("Fig. 1 GPT-4 Turbo had an accuracy of 0.71.", "GPT-4 accuracy", "0.71", "unchecked"),
        ("Fig. 1 Model A had an accuracy of 0.71.", "Model B accuracy", "0.71", "unchecked"),
        ("Fig. 1 Dice of the left lung was 0.71.", "right lung Dice", "0.71", "unchecked"),
        ("Fig. 1 The accuracy of A and B was 0.71 and 0.64, respectively.", "B accuracy", "0.71", "unchecked"),
        ("Fig. 1 A was better than B with an accuracy of 0.71.", "B accuracy", "0.71", "unchecked"),
        ("Fig. 1 A failed, but B reached an accuracy of 0.71.", "A accuracy", "0.71", "unchecked"),
        ("Fig. 1 The accuracy of A improved by 0.05.", "A accuracy", "0.05", "unchecked"),
    ],
)
def test_a_sentence_confirms_only_the_thing_it_names(caption, name, value, expected):
    assert check(seen(name, value), figure(caption))[0] == expected


def test_words_in_a_figure_need_their_name_too():
    element = figure("Fig. 1 The encoder is a ViT and the decoder is GPT-2. The text encoder is not frozen.")
    words = [PrintedWord(0, 0, 10, 8, "Adapter")]
    assert check(seen("decoder", "GPT-2"), element)[0] == "matched"
    assert check(seen("encoder", "GPT-2"), element)[0] == "unchecked"
    assert check(seen("text encoder", "frozen"), element)[0] == "unchecked"
    assert check(seen("decoder", "Adapter"), element, words=words) == ("printed", "PMC1-fig-1")


# --- Tables whose header row was cut off ---


def test_a_row_of_results_never_becomes_the_header():
    rows = [["R2GEN", "0.470", "0.304"], ["CMCA", "0.496", "0.349"]]
    for marked in (0, 1):
        element = table(table_data(rows, header_rows=marked))
        grid = TableGrid(element.table)
        assert grid.header_rows == 0
        assert "column 2" in grid.to_text().splitlines()[0]
        assert "| R2GEN | 0.470 | 0.304 |" in grid.to_text()
        assert check(seen("x", "0.496", row="CMCA", column="0.470"), element)[0] == "unchecked"


def test_numbers_can_be_column_names():
    grid = TableGrid(table_data([["Model", "2019", "2020"], ["A", "0.81", "0.83"]], header_rows=0))
    assert grid.header_rows == 1


# --- Text inside a vector figure ---


def chart_pdf(path, rotation: int = 0):
    document = pymupdf.open()
    page = document.new_page(width=400, height=400)
    for step in range(6):
        page.insert_text((40, 300 - 40 * step), f"{0.2 * step:.1f}", fontsize=8)
    for x, value in ((90, "0.62"), (150, "0.80"), (210, "0.71")):
        page.insert_text((x, 180), value, fontsize=8)
    page.set_rotation(rotation)
    document.save(path)
    return path


@pytest.mark.parametrize("rotation", [0, 90])
def test_axis_scale_does_not_confirm_a_guess(tmp_path, rotation):
    words = words_in_region(chart_pdf(tmp_path / "a.pdf", rotation), FULL)
    assert len(words) == 9
    assert {w.text for w in without_axis_ticks(words)} == {"0.62", "0.80", "0.71"}
    element = figure("Fig. 1 Scores.")
    # The number is there, but nothing says that it belongs to A.
    assert check(seen("A", "0.62"), element, words=words) == ("printed", "PMC1-fig-1")
    assert check(seen("A", "0.60"), element, words=words)[0] == "unchecked"
    assert check(seen("A", "0.62", "estimated"), element, words=words)[0] == "unchecked"


def test_region_limits_the_words(tmp_path):
    region = FULL.model_copy(update={"bbox": FULL.bbox.model_copy(update={"x1": 0.2})})
    assert len(words_in_region(chart_pdf(tmp_path / "a.pdf"), region)) == 6


def test_logarithmic_scale_is_a_scale():
    words = [PrintedWord(50 * n, 0, 50 * n + 5, 8, text) for n, text in enumerate(("1", "10", "100", "1000"))]
    assert without_axis_ticks(words) == []


# --- Direction of text ---


@pytest.mark.parametrize(
    ("text_rotation", "page_rotation", "expected"), [(0, 0, 0), (90, 0, 270), (270, 0, 90), (0, 90, 90)]
)
def test_sideways_tables_are_turned_upright(tmp_path, text_rotation, page_rotation, expected):
    document = pymupdf.open()
    page = document.new_page(width=400, height=400)
    page.insert_text((200, 200), "Model AUROC Sensitivity", rotate=text_rotation)
    page.set_rotation(page_rotation)
    document.save(tmp_path / "a.pdf")
    assert turned_by(tmp_path / "a.pdf", FULL) == expected
    pixels = document[0].get_pixmap()
    pixels.save(tmp_path / "a.png")
    straight = load_rgb(upright(tmp_path / "a.png", expected, tmp_path / "cache")).convert("L").point(lambda v: 255 - v)
    left, top, right, bottom = straight.getbbox()
    assert right - left > 3 * (bottom - top)


# --- Queries from sentences that cite a figure ---


def test_citing_queries_hide_the_label():
    text = (
        "We follow earlier work. As shown in Fig. 1, the proposed encoder fuses image and text features. "
        "Figures 1 and 2 are related. Table 1 is short."
    )
    queries = citing_queries([figure("Fig. 1 Overview."), paragraph(text), table(None)])
    assert [q.target for q in queries] == ["PMC1-fig-1"]
    assert queries[0].text == "the proposed encoder fuses image and text features"
