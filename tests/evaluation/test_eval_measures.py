"""Matching, metrics and statistics on cases that can be checked by hand."""

from __future__ import annotations

import math

import numpy as np
import pytest
from eval_helpers import CONFIGS, make_answer, make_evidence, make_question, make_refusal, make_report

from mari.config import PROJECT_ROOT
from mari.contracts.base import utc_now
from mari.contracts.benchmark import GoldEvidence, QuestionType
from mari.contracts.evidence import EvidenceKind
from mari.contracts.trace import AgentRole, RunError, ToolCallRecord
from mari.evaluation.judge import AnswerGrade, ClaimCheck, Judgement, RubricItem
from mari.evaluation.matching import Found, matches, quote_is_on_page, share_found
from mari.evaluation.metrics import METRICS, measure, retrieval_scores
from mari.evaluation.stats import agreement, holm, mean_interval, paired_difference
from mari.providers.pricing import PriceTable

PRICES = PriceTable.load(PROJECT_ROOT / "configs" / "pricing.yaml")


class Pages:
    def __init__(self, items=None, pages=None, captions=None, records=()) -> None:
        self.items, self.pages, self.captions, self.records = items or {}, pages or {}, captions or {}, records

    def found(self, item_id):
        return self.items.get(item_id)

    def page_text(self, paper_id, page):
        return self.pages.get((paper_id, page), "")

    def caption_page(self, element_id):
        return self.captions.get(element_id)

    def record(self, evidence_id):
        return next((r for r in self.records if r.evidence_id == evidence_id), None)


# --- Matching ---


def test_line_breaks_hyphens_and_ligatures_do_not_matter():
    assert share_found("the classifier was fine-tuned", "The classi\ufb01er was fine-\ntuned on X-rays") == 1


def test_a_quote_cut_by_a_chunk_border_is_found_when_half_of_it_is_there():
    quote = "We trained the model with 377,110 pairs of images and reports from the MIMIC-CXR data set."
    gold = GoldEvidence(paper_id="PMC1", page=1, quote=quote)
    assert matches(Found("PMC1", (1,), quote[:60], None), gold)
    assert not matches(Found("PMC1", (1,), quote[:25], None), gold)
    assert not matches(Found("PMC2", (1,), quote, None), gold)


def test_figures_match_by_label_within_the_same_paper():
    gold = GoldEvidence(paper_id="PMC1", page=4, label="Figure 2")
    assert matches(Found("PMC1", (4,), "", "Fig. 2"), gold)
    assert not matches(Found("PMC1", (4,), "", "Figure 3"), gold)
    assert not matches(Found("PMC1", (4,), "", None), gold)


def test_a_quote_must_be_on_the_page_it_names():
    record = make_evidence("PMC1", 2, "The accuracy was 0.91.")
    assert quote_is_on_page(record, Pages(pages={("PMC1", 2): "Results. The accu-\nracy was 0.91. Next"}))
    assert not quote_is_on_page(record, Pages(pages={("PMC1", 3): "The accuracy was 0.91."}))


TABLE = "Table 1 Results.\nModel | AUC [95% CI] | F1\nAlpha | 0.91 [0.88, 0.94] | 0.80\nBeta | 0.85 [0.80, 0.90] | 0.75"
SHUFFLED = "Results\nAlpha Beta\n0.91\n0.85\n[0.88,\n0.94] [0.80, 0.90]\n0.80 0.75 Table 1 Model AUC [95% CI] F1"


def test_a_table_is_compared_value_by_value():
    record = make_evidence("PMC1", 2, TABLE, "Table 1", "PMC1-tab-1", EvidenceKind.TABLE)
    assert share_found(TABLE, SHUFFLED) < 0.8  # the PDF stores the cells in another order
    assert quote_is_on_page(record, Pages(pages={("PMC1", 2): SHUFFLED})) is True
    other = SHUFFLED.replace("0.91", "0.71").replace("0.85", "0.65").replace("0.75", "0.55").replace("0.94", "0.74")
    assert quote_is_on_page(record, Pages(pages={("PMC1", 2): other})) is False


def test_a_figure_without_a_caption_has_no_location_score():
    record = make_evidence("PMC1", 2, "", "Figure 1", "PMC1-fig-1", EvidenceKind.FIGURE)
    assert quote_is_on_page(record, Pages(pages={("PMC1", 2): "Text."})) is None
    question = make_question()
    answer = make_answer(question, report=make_report(question, "It is blue.", [record]))
    assert not any(name.startswith("location") for name in _measure(answer, question))


def test_a_caption_may_stand_on_the_next_page():
    record = make_evidence("PMC1", 2, "Fig. 1 The whole model.", "Figure 1", "PMC1-fig-1", EvidenceKind.FIGURE)
    pages = {("PMC1", 2): "Text.", ("PMC1", 3): "Fig. 1 The whole model."}
    assert quote_is_on_page(record, Pages(pages=pages)) is False
    assert quote_is_on_page(record, Pages(pages=pages, captions={"PMC1-fig-1": 3})) is True


# --- Retrieval ---


def _two_pieces():
    gold = [
        GoldEvidence(paper_id="PMC1", page=1, label="Table 1"),
        GoldEvidence(paper_id="PMC2", page=3, label="Table 2"),
    ]
    return make_question(evidence=[g.model_dump() for g in gold])


def _hit(paper, label, page=1):
    return Found(paper, (page,), "", label)


def test_retrieval_scores_by_hand():
    noise = _hit("PMC9", None)
    items = [noise, _hit("PMC1", "Table 1"), _hit("PMC1", "Table 1"), noise, noise, _hit("PMC2", "Table 2", 3)]
    scores = retrieval_scores(items, _two_pieces())
    assert scores["recall_5"] == 0.5
    assert scores["recall_10"] == 1
    assert scores["mrr"] == 0.5
    ideal = 1 + 1 / math.log2(3)
    assert scores["ndcg_10"] == pytest.approx((1 / math.log2(3) + 1 / math.log2(7)) / ideal)
    assert scores["all_found_10"] == 1
    assert scores["page_recall_10"] == 1


def test_nothing_found_scores_zero_and_unanswerable_questions_have_no_score():
    assert set(retrieval_scores([None, _hit("PMC9", None)], _two_pieces()).values()) == {0}
    assert retrieval_scores([], make_question(kind=QuestionType.UNANSWERABLE)) == {}


def test_images_do_not_push_passages_down():
    question = _two_pieces()
    noise = {f"PMC9-c{n:04d}": _hit("PMC9", None) for n in range(6)}
    noise |= {f"PMC9-fig-{n}": _hit("PMC9", "Figure 1") for n in range(6)}
    items = noise | {"PMC1-c0001": _hit("PMC1", "Table 1"), "PMC2-tab-2": _hit("PMC2", "Table 2", 3)}
    passages = [*[i for i in noise if "-c" in i], "PMC1-c0001"]
    images = ["PMC9-fig-1", "PMC2-tab-2"]
    base = make_answer(question, "E4", make_refusal(question), tuple(passages))
    more = make_answer(question, "E5", make_refusal(question), tuple(passages), images=tuple(images))
    e4, e5 = (
        _measure(base, question, pages=Pages(items), setup="E4"),
        _measure(more, question, pages=Pages(items), setup="E5"),
    )
    assert e4["recall_10"] == e5["recall_10"] == 0.5
    assert "image_recall_5" not in e4
    assert e5["image_recall_5"] == 0.5


def test_a_caption_is_not_the_values_of_a_table():
    question = _two_pieces()
    items = {
        "PMC1-c0001": _hit("PMC1", "Table 1"),
        "PMC2-c0001": Found("PMC2", (3,), "a | b", "Table 2", table_values=True),
    }
    scores = _measure(make_answer(question, ranking=tuple(items)), question, pages=Pages(items))
    assert (scores["recall_10"], scores["table_values_10"]) == (1, 0.5)


def test_what_the_writer_saw_is_scored_apart_from_the_ranking():
    question = make_question()
    gold = make_evidence("PMC1", 2, question.evidence[0].quote)
    seen = make_answer(question, "E4", make_refusal(question), evidence_shown=[gold.evidence_id])
    assert _measure(seen, question, pages=Pages(records=[gold]), setup="E4")["gold_shown"] == 1
    assert _measure(make_answer(question, "E4"), question, setup="E4")["gold_shown"] == 0  # a failed run


# --- Answers ---


def _measure(answer, question, judgement=None, pages=None, setup="E1"):
    return measure(answer, question, CONFIGS[setup].factors, pages or Pages(), PRICES, judgement)


def test_failures_and_refusals_are_scored_by_rule():
    question, impossible = make_question(), make_question(9, QuestionType.UNANSWERABLE)
    failed = _measure(make_answer(question), question)
    assert (failed["correctness"], failed["completed"]) == (0, 0)
    refused = _measure(make_answer(question, report=make_refusal(question)), question)
    assert (refused["correctness"], refused["wrong_refusal"], refused["completed"]) == (0, 1, 1)
    right = _measure(make_answer(impossible, report=make_refusal(impossible)), impossible)
    assert (right["correctness"], right["correct_refusal"]) == (1, 1)
    made_up = _measure(make_answer(impossible, report=make_report(impossible, "It is 0.9.", [])), impossible)
    assert made_up["correct_refusal"] == 0
    assert "correctness" not in made_up  # "the papers do not say" in other words may still be right, so it is read


def test_an_answer_nobody_has_read_has_no_correctness():
    question = make_question()
    scores = _measure(make_answer(question, report=make_report(question, "0.01", [])), question)
    assert "correctness" not in scores and "judge_correctness" not in scores


def test_citation_scores():
    question = make_question()
    good = make_evidence("PMC1", 2, question.evidence[0].quote)
    misplaced = make_evidence("PMC1", 3, "Something that is not on this page.")
    report = make_report(question, "It reached 0.01.", [good, misplaced])
    check = ClaimCheck(claim_id="cl-001", label="partial", supporting_ids=[good.evidence_id], stated_anywhere=True)
    grade = AnswerGrade(
        rubric=[RubricItem(number=1, met=True), RubricItem(number=2, met=False)], conflicts=[], correctness="partly",
        reason="x",
    )  # fmt: skip
    judgement = Judgement(basis="b", judge_model="j", stand_in=True, grade=grade, claims=[check], judged_at=utc_now())
    pages = Pages(pages={("PMC1", 2): good.quote, ("PMC1", 3): "Other text."})
    scores = _measure(make_answer(question, report=report), question, judgement, pages)
    assert scores["citation_coverage"] == 1
    assert scores["location_accuracy"] == scores["location_text"] == 0.5
    assert scores["gold_cited"] == 1
    assert scores["citation_precision"] == 0.5
    assert scores["faithfulness"] == 1
    assert scores["unsupported_rate"] == 1
    assert (scores["judge_correctness"], scores["judge_completeness"]) == (0.5, 0.5)
    direct = _measure(make_answer(question, "E0", report), question, judgement, pages, "E0")
    assert not {"recall_5", "citation_coverage", "unsupported_rate"} & direct.keys()


def test_tool_use_and_recovery():
    def call(ok, code=None, attempts=1):
        return ToolCallRecord(
            call_id="c", role=AgentRole.EVIDENCE, tool="t", arguments={}, ok=ok, error_code=code, attempts=attempts,
            latency_ms=1, started_at=utc_now(),
        )  # fmt: skip

    def error(code, recovered):
        return RunError(node="n", code=code, message="m", recovered=recovered, at=utc_now())

    question = make_question()
    calls = [call(True), call(True, attempts=2), call(False, "INVALID_ARGUMENT"), call(False, "TIMEOUT", 3)]
    errors = [error("TIMEOUT", True), error("cached_reading", True)]
    answer = make_answer(question, report=make_refusal(question), tool_calls=calls, errors=errors)
    scores = _measure(answer, question)
    assert scores["tool_use"] == 0.75  # a timeout is not the agent's mistake
    assert scores["recovery"] == 1
    failed = make_answer(question, errors=[error("x", False), error("y", True)])
    assert _measure(failed, question)["recovery"] == 0


def test_every_score_is_described():
    question = make_question()
    assert _measure(make_answer(question, report=make_refusal(question)), question).keys() <= METRICS.keys()


# --- Statistics ---


def test_intervals_and_differences():
    assert mean_interval([]) is None
    flat = mean_interval([1.0] * 10)
    assert (flat.value, flat.low, flat.high) == (1, 1, 1)
    new = {f"q{i}": 1.0 for i in range(20)} | {"only-new": 0.0}
    old = {f"q{i}": 0.0 for i in range(20)} | {"only-old": 1.0}
    better = paired_difference(new, old)
    assert (better.n, better.value, better.low) == (20, 1, 1)
    assert better.p_value < 0.001
    assert paired_difference(new, new).p_value == 1
    assert paired_difference({"a": 1}, {"b": 1}) is None
    assert paired_difference(new, old) == better  # same data, same result


def test_interval_matches_theory():
    values = np.random.default_rng(3).normal(0, 1, 400)
    found = mean_interval(list(values))
    half = 1.96 * values.std() / 20
    assert found.high - found.low == pytest.approx(2 * half, rel=0.06)


def test_conditions_that_do_not_differ_are_rarely_called_different():
    rng = np.random.default_rng(1)
    false_alarms = 0
    for seed in range(150):
        a, b = rng.choice([0, 0.5, 1], (2, 100), p=[0.3, 0.2, 0.5])
        found = paired_difference(dict(enumerate(a)), dict(enumerate(b)), seed)
        false_alarms += found.p_value < 0.05
    assert false_alarms <= 16  # 7.5 expected; more than 16 has a chance below 0.2%


def test_holm_by_hand():
    assert holm({"a": 0.01, "b": 0.04, "c": 0.03}) == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})
    assert holm({"a": 0.9, "b": 0.8}) == {"b": 1, "a": 1}


def test_agreement_by_hand():
    assert agreement([(0, 0), (1, 1), (0.5, 0.5)]) == (1, 1)
    same, kappa = agreement([(0, 1), (1, 0)])
    assert (same, kappa) == (0, -1)
    assert agreement([(1, 1), (1, 0)]) == (0.5, None)
