"""Deterministic claim checks and the evidence pack."""

from __future__ import annotations

import pytest
from fakes import make_paper

from mari.agents.checks import check_numbers, missing_numbers, numbers_in
from mari.agents.evidence import graph_query
from mari.agents.evidence_pack import EvidencePack, _merge_readings, build_pack, cost_of, fuse, visual_record, within
from mari.config import PROJECT_ROOT
from mari.contracts.agents import EvidenceFindings, MultimodalFindings
from mari.contracts.documents import ElementKind
from mari.contracts.evidence import EvidenceRecord, ReadingCheck, VisualInterpretation, VisualReading
from mari.contracts.experiment import load_experiments


@pytest.mark.parametrize(
    ("claim", "source", "missing"),
    [
        ("It reached 0.81.", "an F1 of 0.81 (0.79-0.83)", []),
        ("It reached 0.79.", "an F1 of 0.81 (0.79-0.83)", []),
        ("It reached 0.83.", "an F1 of 0.81 (0.79–0.83)", []),
        ("It reached 81%.", "an F1 of 0.81", []),
        ("It reached 0.81.", "an accuracy of 81 %", []),
        ("It reached 0.8.", "an F1 of 0.81", ["0.8"]),
        ("It has 227827 studies.", "227,827 studies", []),
        ("It has 1,000 studies.", "with 100 studies", ["1000"]),
        ("It uses 3 datasets.", "We use three datasets.", []),
        ("GPT-4 and ResNet50 on CheXpert 5x200 (F1)", "nothing", []),
        ("See Table 3 and Figure 2.", "nothing", []),
        ("It reached 0.81.", "0·81 in the Lancet", []),
        ("It improved by 0.05.", "from 0.76 to 0.81", ["0.05"]),
        ("It reached 0.810.", "0.81", []),
    ],
)
def test_numbers_have_to_be_in_the_source(claim, source, missing):
    assert missing_numbers(claim, source) == missing


def test_a_number_is_read_once():
    assert [str(n.value) for n in numbers_in("0.81, 12% and 1,234.5.")] == ["0.81", "12", "1234.5"]


def _figure(value: str, check: ReadingCheck, question: str = "q", text: str = "It rises.") -> EvidenceRecord:
    element = make_paper("PMC1")[1].element("PMC1-fig-1")
    matched = element.element_id if check is ReadingCheck.MATCHED else None
    reading = VisualReading(name="AUC", value=value, check=check, matched_element_id=matched)
    interpretation = VisualInterpretation(
        element_id=element.element_id,
        model="m",
        prompt_sha="s",
        question=question,
        description=text,
        readings=[reading],
    )
    return EvidenceRecord.from_visual(element, interpretation)


def test_values_read_from_images_are_told_apart():
    claim = "The AUC is 0.7."
    matched = check_numbers(claim, [_figure("0.7", ReadingCheck.MATCHED)])
    unchecked = check_numbers(claim, [_figure("0.7", ReadingCheck.UNCHECKED)])
    wrong = check_numbers(claim, [_figure("0.7", ReadingCheck.MISMATCHED)])
    absent = check_numbers(claim, [_figure("0.6", ReadingCheck.UNCHECKED)])
    assert (matched.passed, matched.detail) == (True, None)
    assert unchecked.passed and "not confirmed" in unchecked.detail
    assert not wrong.passed and "another value" in wrong.detail
    assert not absent.passed and "0.7" in absent.detail


def _findings(key: str, records, **more) -> EvidenceFindings:
    return EvidenceFindings(sub_question_id=key, evidence=records, sufficient=True, **more)


def test_sub_questions_share_the_evidence_budget():
    one, two = ([EvidenceRecord.from_chunk(c) for c in make_paper(p)[2]] for p in ("PMC1", "PMC2"))
    limit = cost_of(one[0]) + cost_of(two[0]) + 1
    pack = build_pack({"sq-01": _findings("sq-01", one), "sq-02": _findings("sq-02", two)}, {}, limit)
    assert [r.paper_id for r in pack.records] == ["PMC1", "PMC2"]
    assert len(within(one, 10_000)) == 3 and within(one, 0) == []


def test_one_figure_read_twice_is_one_record_with_both_readings():
    first = _figure("0.7", ReadingCheck.UNCHECKED, "a?", "First.")
    second = _figure("0.9", ReadingCheck.UNCHECKED, "b?", "Second.")
    visual = {
        key: MultimodalFindings(sub_question_id=key, evidence=[record])
        for key, record in (("sq-01", first), ("sq-02", second))
    }
    pack = build_pack({}, visual, 10_000)
    assert len(pack.records) == 1
    assert [r.value for r in pack.records[0].interpretation.readings] == ["0.7", "0.9"]
    assert "First." in pack.render() and "Second." in pack.render()


def test_a_long_table_does_not_fill_the_budget():
    element = make_paper("PMC1")[1].element("PMC1-fig-1")
    table = element.model_copy(update={"text": "1 2 3 " * 5000, "kind": ElementKind.TABLE})
    interpretation = VisualInterpretation(element_id=table.element_id, model="m", prompt_sha="s", description="d")
    record = visual_record(table, interpretation, 2000)
    assert record.quote == element.caption and record.interpretation is not None


def test_handles_hide_the_ids_and_unknown_ones_are_reported():
    records = [EvidenceRecord.from_chunk(c) for c in make_paper("PMC1")[2]]
    pack = EvidencePack(records)
    assert "[E2] PMC1, page 2" in pack.render() and records[0].evidence_id not in pack.render()
    assert pack.resolve(["E2", "[e1, E2]", "E9"]) == ([records[1].evidence_id, records[0].evidence_id], ["E9"])


def test_fusion_prefers_what_several_searches_found():
    assert fuse([["a", "b", "c"], ["c", "d"]]) == ["c", "a", "b", "d"]
    assert fuse([]) == []


@pytest.mark.parametrize(
    ("entities", "kind"),
    [
        (["dataset:chexpert"], "models_on_dataset"),
        (["model:a"], "neighbours"),
        (["model:a", "model:b"], "shared_datasets"),
        (["model:a", "dataset:chexpert"], "paths_between"),
        (["model:a", "metric:auc", "dataset:chexpert"], "results_for_metric"),
    ],
)
def test_the_graph_question_follows_from_the_entities(entities, kind):
    config = load_experiments(PROJECT_ROOT / "configs" / "experiments")["E4"]
    assert graph_query(config, entities).kind == kind


def test_a_contradicted_reading_stays_contradicted_when_readings_are_merged():
    element = make_paper("PMC1")[1].element("PMC1-fig-1")

    def record(check: ReadingCheck) -> EvidenceRecord:
        source = element.element_id if check is ReadingCheck.MATCHED else None
        reading = VisualReading(name="A", value="0.5", check=check, matched_element_id=source)
        interpretation = VisualInterpretation(
            element_id=element.element_id, model="m", prompt_sha="p", description="d", readings=[reading]
        )
        return EvidenceRecord.from_visual(element, interpretation)

    def merged(*checks: ReadingCheck) -> list[ReadingCheck]:
        return [r.check for r in _merge_readings([record(c) for c in checks]).interpretation.readings]

    matched, mismatched, printed = ReadingCheck.MATCHED, ReadingCheck.MISMATCHED, ReadingCheck.PRINTED
    assert merged(matched, mismatched) == merged(mismatched, matched) == [mismatched]
    assert merged(printed, matched) == [matched]
    assert merged(ReadingCheck.UNCHECKED, printed) == [printed]
