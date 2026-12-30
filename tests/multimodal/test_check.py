from __future__ import annotations

import pytest

from mari.contracts.evidence import VisualInterpretation
from mari.multimodal import VisualReadingResult
from mari.multimodal.check import CASES, SHORT, is_correct, load_cases, run_cases
from mari.providers.llm import ScriptedModel


def reply(answer: str | None) -> dict:
    return {"visual_type": "other", "description": "Shown.", "answerable": answer is not None, "answer": answer}


def perfect(request) -> dict:
    question = next(
        q for c in load_cases() for q in c.questions if request.user.endswith(f"Question: {q.question} {SHORT}")
    )
    if question.abstain:
        return reply(None)
    return reply(" ".join([*question.words[:1], *(str(n) for n in question.numbers[:1])]))


async def test_every_case_can_be_passed_and_failed(tmp_path):
    cases = load_cases()
    assert all((CASES / f"{case.element_id}.png").is_file() for case in cases)
    rows, usage = await run_cases(ScriptedModel(perfect), tmp_path / "a", cases)
    assert len(rows) == 21
    assert all(row["correct"] for row in rows)
    assert len(usage) == len(rows)
    rows, _ = await run_cases(ScriptedModel(lambda request: reply("It is 123456.")), tmp_path / "b", cases)
    assert not any(row["correct"] for row in rows)


def test_cases_are_valid_elements():
    for case in load_cases():
        assert case.element().label == case.label
        assert "CC BY" in case.source


@pytest.mark.parametrize(
    ("element_id", "number", "answer", "right"),
    [
        ("PMC11300764-fig-8", 0, "Higher than the ground truth.", True),
        ("PMC11300764-fig-8", 0, "The IQAGPT score is lower.", False),
        ("PMC12340779-fig-2", 1, "Frozen; only the prediction head is trainable.", True),
        ("PMC12340779-fig-2", 1, "Both encoders are trainable, not frozen.", False),
        ("PMC12340779-fig-2", 1, "They are not frozen.", False),
        ("PMC12623885-fig-2", 0, "Gemini 2.0, about 52%", True),
        ("PMC12623885-fig-2", 0, "OpenAI o1 is highest at 47%.", False),
        ("PMC12623885-fig-2", 0, "OpenAI o1 with 52%, ahead of Gemini 2.0", False),
        ("PMC13065592-fig-2", 0, "57", True),
        ("PMC13065592-fig-2", 0, "143", False),
        ("PMC13065592-fig-2", 0, "57 or 143", False),
        ("PMC13405723-fig-5", 0, "Prompt tuning.", True),
        ("PMC13405723-fig-5", 0, "LoRA, unlike prompt tuning.", False),
        ("PMC13019336-fig-4", 0, "0.86 (95% CI: 0.83, 0.90)", True),
        ("PMC13019336-fig-4", 0, "AUC = 0.864", True),
        ("PMC13019336-fig-4", 0, "0.87", False),
        ("PMC11504957-fig-6", 0, "About 0.41 at epoch 3", True),
        ("PMC13065592-tab-3", 1, "27.58%", True),
        ("PMC13065592-tab-3", 1, "0.2758%", False),
        ("PMC10884898-tab-1", 1, "ORGAN, with a BLEU-1 of 0.510", True),
        ("PMC10884898-tab-1", 1, "ORGAN", False),
    ],
)
def test_only_the_answer_is_scored(element_id, number, answer, right):
    question = next(c for c in load_cases() if c.element_id == element_id).questions[number]
    # The description names every candidate, as a good one would. It must not turn a wrong answer into a right one.
    everything = " ".join([*question.words, *question.others, *(str(n) for n in question.numbers), "57 143 47 lower"])
    reading = VisualInterpretation(element_id=element_id, model="m", prompt_sha="p", description=everything)
    assert is_correct(question, VisualReadingResult(reading, True, [], answer)) is right
    assert not is_correct(question, VisualReadingResult(reading, True, []))
