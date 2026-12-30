"""Problems found by the second check of 2026-12-26 (R1, R3, R4, R5 and R7 of its list).

Both directions matter: a rule that is too strict removes true claims, and only the setups that verify pay for it.
"""

from __future__ import annotations

import pytest
from fakes import Script, handle_of, make_backends, make_paper
from test_cross_check import CONFIGS, QUESTION, claim, system

from mari.agents.checks import check_numbers, missing_numbers, rests_on_a_reading
from mari.contracts.evidence import EvidenceRecord, ReadingCheck, VisualInterpretation, VisualReading
from mari.contracts.report import Claim
from mari.providers.llm import LLMError


@pytest.fixture
def backends(tmp_path):
    return make_backends(tmp_path)


TABLE = "Accuracy of the models.\nGPT-4 | 72.7 | 80.8\nBLIP | 0.6 ± 0.4 | 81"


@pytest.mark.parametrize(
    ("text", "source"),
    [
        # R1: tables often print percentages without a sign
        ("GPT-4 scored 72.7%.", TABLE),
        ("GPT-4 scored 72.7%.", "GPT-4 72.7 80.8"),
        ("BLIP scored 81%.", TABLE),
        ("BLIP scored 0.6% ± 0.4%.", TABLE),
        ("The accuracy was 93.5±0.4%.", "93.5 ± 0.4"),
        ("The F1 score was 81.2.", "F1 of 81.2%"),
        ("It improves accuracy by 5.2 points.", "an improvement of 5.2% in accuracy"),
        ("The Dice score was 0.91.", "Dice 91.0"),
        # R4
        ("It was evaluated on three datasets.", "evaluated on MIMIC-CXR, CheXpert and PadChest"),
        ("It used 152k samples.", "152 k training samples"),
        ("It has 7 billion parameters.", "LLaMA-7B"),
        ("The AUROC was 0.81 (95% CI 0.79 to 0.83).", "AUROC 0.81 [0.79, 0.83]"),
        ("Accuracy was 85%.", "Accuracy was 85.05%"),
        ("It rose from 72.7% to 80.8%, by 8.1 points.", "72.7% and 80.8%"),
        ("Images have 224 x 224 pixels.", "224x224"),
        ("It covers 14 findings.", "ChestX-ray14"),
        # Units in another spelling
        ("It takes 3.2 seconds.", "3.2s per image"),
        ("It is 2 times faster.", "a twofold speed-up"),
        ("It is 12 hours long.", "12 h"),
    ],
)
def test_a_true_claim_is_not_removed_by_a_rule(text, source):
    assert missing_numbers(text, source) == []


@pytest.mark.parametrize(
    ("text", "source"),
    [
        ("GPT-4 scored 72.9%.", TABLE),
        ("Accuracy was 81%.", "We enrolled 81 patients. Accuracy (%) is given below."),
        ("The error was 0.5%.", "The F1 was 0.5."),
        ("Accuracy was 1%.", "n = 1"),
        ("Accuracy was 7%.", "7 (12.5%)"),
        ("20-30% of patients improved.", "20 patients and 30%"),
        ("It was tested on seven datasets.", "It was tested on three public datasets."),
        ("It was tested on sixteen datasets.", "tested on many datasets"),
        ("The interval is a 99% CI.", "0.81 (95% CI 0.79 to 0.83)"),
        ("It scored 0.8.", "0.81"),
        ("It rose from 72.7% to 80.8%, by 9.1 points.", "72.7% and 80.8%"),
        ("It took 12 h.", "It took 12 min."),
        ("Slices of 5 mm.", "Slices of 5 cm."),
        ("It took 5 ms.", "It took 5 s."),
        ("It needs 3 GB.", "It needs 3 MB."),
        ("A score of 227.", "227 827 studies"),
    ],
)
def test_a_wrong_value_is_still_refused(text, source):
    assert missing_numbers(text, source)


MATCHED, UNCHECKED = ReadingCheck.MATCHED, ReadingCheck.UNCHECKED


def figure(*readings: tuple[str, str, ReadingCheck]) -> EvidenceRecord:
    element = make_paper("PMC1")[1].element("PMC1-fig-1")
    found = [
        VisualReading(name=n, value=v, check=c, matched_element_id=element.element_id if c is MATCHED else None)
        for n, v, c in readings
    ]
    interpretation = VisualInterpretation(
        element_id=element.element_id, model="m", prompt_sha="s", description="Bars.", readings=found
    )
    return EvidenceRecord.from_visual(element, interpretation)


def test_r7_the_longest_name_wins():
    both = figure(("LLaVA accuracy", "0.50", MATCHED), ("LLaVA-Med accuracy", "0.81", MATCHED))
    passed = {
        (name, value): check_numbers(f"{name} has an accuracy of {value}.", [both]).passed
        for name in ("LLaVA", "LLaVA-Med")
        for value in ("0.50", "0.81")
    }
    assert passed == {
        ("LLaVA", "0.50"): True,
        ("LLaVA", "0.81"): False,
        ("LLaVA-Med", "0.50"): False,
        ("LLaVA-Med", "0.81"): True,
    }
    alone = figure(("LLaVA accuracy", "0.50", MATCHED))
    assert not check_numbers("LLaVA-Med has an accuracy of 0.50.", [alone]).passed
    letters = figure(("Model A accuracy", "0.50", MATCHED), ("Model B accuracy", "0.81", MATCHED))
    assert not check_numbers("Model A has an accuracy of 0.81.", [letters]).passed


@pytest.mark.parametrize(
    ("text", "readings"),
    [
        ("About 46.9% of patients responded completely.", [("CR (complete response) rate", "46.9%")]),
        ("On IU X-Ray the reading level ends at about 8.", [("Mean FKGL, IU X-Ray, final epoch", "8")]),
        (
            "300 of 353 reports sought were not retrieved.",
            [("Reports not retrieved", "300"), ("Reports sought for retrieval", "353")],
        ),
        ("112 patients had a glioma.", [("Excluded", "175"), ("IDH-wildtype diffuse glioma, NOS", "112")]),
    ],
)
def test_r4_a_reading_with_another_wording_is_unconfirmed_and_not_unsupported(text, readings):
    record = figure(*((name, value, UNCHECKED) for name, value in readings))
    assert check_numbers(text, [record]).passed
    assert rests_on_a_reading(Claim(claim_id="cl-001", kind="number", text=text, evidence_ids=[]), [record])


def test_r5_the_warning_about_images():
    def warned(text: str, *records: EvidenceRecord, kind: str = "comparison") -> bool:
        return rests_on_a_reading(Claim(claim_id="cl-001", kind=kind, text=text, evidence_ids=[]), records)

    passage = EvidenceRecord.from_chunk(make_paper("PMC1")[2][0])
    unread = EvidenceRecord.from_visual(make_paper("PMC1")[1].element("PMC1-fig-1"))
    trend = figure(("trend", "BetaCXR above AlphaCXR", UNCHECKED))
    assert warned("BetaCXR is more accurate than AlphaCXR in every class.", trend)
    assert not warned("The figure shows a bar for each class.", unread, kind="visual"), "no model read this figure"
    assert not warned("AlphaCXR was trained on MIMIC-CXR.", passage, kind="visual")
    assert not warned("AlphaCXR was trained on MIMIC-CXR.", passage, trend), "the passage says all of it"
    by_class = figure(("accuracy, class 1", "0.66", MATCHED))
    assert not warned("BetaCXR reached an accuracy of 0.66 for class 1.", by_class, kind="visual")
    assert warned("BetaCXR reached 0.66 for class 1.", figure(("accuracy, class 1", "0.66", UNCHECKED)))


async def test_r1_the_judge_decides_and_is_told_what_is_unclear(backends):
    for chunk in backends.passages.chunks:
        if "0.81" in chunk.text:
            chunk.text = chunk.text.replace("0.81", "81.3")
    text = "AlphaCXR reached an F1 score of 81.3% on CheXpert."
    for label, status in (("supported", "answered"), ("unsupported", "abstained")):
        model = Script(
            synthesis=lambda r: {"claims": [claim(1, text, handle_of(r, "81.3"))]},
            verification={"verdicts": [{"number": 1, "label": label, "rationale": "r"}]},
            revision={"changes": []},
        )
        report = (await system(model, backends).start(QUESTION, CONFIGS["E6"], label)).report
        assert report.status == status
        judged = next(r.user for r in model.requests if r.prompt_name == "verification")
        assert "[note: Not printed in this form: 81.3%.]" in judged


async def test_r3_a_broken_single_agent_that_kept_nothing_is_a_failed_run(backends):
    search = {"action": "search_passages", "arguments": {"query": QUESTION}}
    for action in ("search_visuals", "search_papers"):
        steps = [search, {"action": action, "arguments": {"query": "x"}}, LLMError("http_503", "overloaded")]
        outcome = await system(Script(single_agent=steps), backends).start(QUESTION, CONFIGS["S1"], action)
        assert outcome.report is None and outcome.failure.code == "search_incomplete"
    finished = Script(single_agent=[search, {"action": "finish"}])
    outcome = await system(finished, backends).start(QUESTION, CONFIGS["S1"], "r")
    assert outcome.report.status == "abstained", "the agent itself decided that nothing fits"
