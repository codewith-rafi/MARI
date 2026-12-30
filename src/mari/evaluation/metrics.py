"""Every measure, computed per question. Averages, intervals and comparisons are made from these values later.

A measure that does not apply to a question is absent, never zero: a refusal has no citations to be right or wrong.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import StrEnum

from ..contracts.api import RunStatus
from ..contracts.benchmark import BenchmarkQuestion, HumanRating
from ..contracts.evidence import EvidenceKind, EvidenceRecord
from ..contracts.experiment import Factors, RetrievalFactor
from ..contracts.mcp_tools import ToolErrorCode
from ..contracts.report import AnswerStatus, Claim, VerdictLabel
from ..providers.pricing import PriceTable
from .costs import spent, standard_cost
from .judge import Judgement
from .matching import Found, Sources, gold_hits, on_gold_page, quote_is_on_page
from .records import StoredAnswer

#: Codes that appear in ``RunDetail.errors`` for information only.
NOT_ERRORS = frozenset({"cached_reading", "budget"})
SEARCHES = frozenset({"search_passages", "search_visuals"})


class Area(StrEnum):
    ANSWERS = "Answers"
    RETRIEVAL = "Retrieval"
    GROUNDING = "Grounding"
    CITATIONS = "Citations"
    ABSTENTION = "Abstention"
    AGENTS = "Agents"
    EFFICIENCY = "Efficiency"


@dataclass(frozen=True)
class Metric:
    name: str
    area: Area
    label: str
    meaning: str
    higher_is_better: bool = True
    percent: bool = True
    by_model: bool = False  # depends on the automatic judge


_A = Area
METRICS: dict[str, Metric] = {
    m.name: m
    for m in (
        Metric("correctness", _A.ANSWERS, "Correctness (human)", "1 correct, 0.5 partly, 0 wrong; the main measure"),
        Metric(
            "completeness", _A.ANSWERS, "Completeness (human)", "Share of rubric items a person found in the answer"
        ),
        Metric("judge_correctness", _A.ANSWERS, "Correctness (judge)", "The same scale, by the judge", by_model=True),
        Metric("judge_completeness", _A.ANSWERS, "Completeness (judge)", "Rubric items, by the judge", by_model=True),
        Metric(
            "gold_shown",
            _A.RETRIEVAL,
            "Gold evidence shown to the writer",
            "Share of the gold evidence, as passage, figure or table, that the answer was written from; "
            "the measure to compare setups with",
        ),
        Metric("recall_5", _A.RETRIEVAL, "Passage recall@5", "Share of the gold evidence in the first 5 passages"),
        Metric("recall_10", _A.RETRIEVAL, "Passage recall@10", "Share of the gold evidence in the first 10 passages"),
        Metric("mrr", _A.RETRIEVAL, "Passage MRR", "1 / rank of the first passage with gold evidence", percent=False),
        Metric("ndcg_10", _A.RETRIEVAL, "Passage nDCG@10", "Rewards gold evidence near the top", percent=False),
        Metric("all_found_10", _A.RETRIEVAL, "All evidence@10", "Every piece of gold evidence is in 10 passages"),
        Metric("page_recall_10", _A.RETRIEVAL, "Page recall@10", "Share of gold pages touched by 10 passages"),
        Metric(
            "table_values_10",
            _A.RETRIEVAL,
            "Table values@10",
            "Share of gold tables whose cells are in the first 10 passages. The measures above also count a "
            "table's caption, which holds no values",
        ),
        Metric(
            "image_recall_5",
            _A.RETRIEVAL,
            "Image recall@5",
            "Share of the gold figures and tables among the first 5 images",
        ),
        Metric("faithfulness", _A.GROUNDING, "Faithful claims", "Claims stated by some source shown", by_model=True),
        Metric(
            "unsupported_rate",
            _A.GROUNDING,
            "Unsupported claims",
            "Claims their own citations do not fully support",
            higher_is_better=False,
            by_model=True,
        ),
        Metric(
            "unsupported_text_rate",
            _A.GROUNDING,
            "Unsupported claims, from text",
            "The same, for claims that cite only printed text",
            higher_is_better=False,
            by_model=True,
        ),
        Metric(
            "unsupported_reading_rate",
            _A.GROUNDING,
            "Unsupported claims, from images",
            "The same, for claims that cite a figure or table read by the vision model. The judge sees that "
            "reading, not the image, so it cannot notice a misread value",
            higher_is_better=False,
            by_model=True,
        ),
        Metric(
            "unsupported_count",
            _A.GROUNDING,
            "Unsupported claims per question",
            "Counts 0 for a refusal",
            higher_is_better=False,
            percent=False,
            by_model=True,
        ),
        Metric(
            "citation_precision",
            _A.CITATIONS,
            "Citation precision",
            "Citations that support their claim",
            by_model=True,
        ),
        Metric(
            "ragas_faithfulness",
            _A.GROUNDING,
            "Ragas faithfulness",
            "Ragas' own measure, second opinion",
            by_model=True,
        ),
        Metric(
            "ragas_context_recall",
            _A.GROUNDING,
            "Ragas context recall",
            "Reference answer covered by the cited evidence",
            by_model=True,
        ),
        Metric("citation_coverage", _A.CITATIONS, "Citation coverage", "Claims with at least one citation"),
        Metric("location_accuracy", _A.CITATIONS, "Location accuracy", "Cited text is on its page"),
        Metric("location_text", _A.CITATIONS, "Location accuracy, text", "The same, for passages"),
        Metric("location_table", _A.CITATIONS, "Location accuracy, tables", "The same, for tables"),
        Metric("location_figure", _A.CITATIONS, "Location accuracy, figures", "The same, for figure captions"),
        Metric("gold_cited", _A.CITATIONS, "Gold evidence cited", "Share of the gold evidence the answer cites"),
        Metric("correct_refusal", _A.ABSTENTION, "Correct refusals", "Unanswerable questions that were declined"),
        Metric(
            "wrong_refusal",
            _A.ABSTENTION,
            "Wrong refusals",
            "Answerable questions that were declined",
            higher_is_better=False,
        ),
        Metric("completed", _A.AGENTS, "Task completion", "Runs that ended with a valid report"),
        Metric("tool_use", _A.AGENTS, "Tool-use accuracy", "Tool calls with valid arguments and existing targets"),
        Metric("recovery", _A.AGENTS, "Recovery", "Failed steps after which the run still finished"),
        Metric(
            "budget_refused",
            _A.AGENTS,
            "Cut short by the budget",
            "Runs in which the budget refused at least one step",
            higher_is_better=False,
        ),
        Metric(
            "vision_failed",
            _A.AGENTS,
            "No figure could be read",
            "Runs that went on without figures because every reading failed",
            higher_is_better=False,
        ),
        Metric(
            "graph_used",
            _A.AGENTS,
            "Graph used",
            "Runs that queried the knowledge graph. In the others the graph can make no difference",
        ),
        Metric(
            "searches",
            _A.EFFICIENCY,
            "Searches",
            "Searches for passages and images",
            percent=False,
            higher_is_better=False,
        ),
        Metric("latency_s", _A.EFFICIENCY, "Latency (s)", "Wall-clock time", higher_is_better=False, percent=False),
        Metric("llm_calls", _A.EFFICIENCY, "Model calls", "", higher_is_better=False, percent=False),
        Metric("tokens", _A.EFFICIENCY, "Tokens", "Input plus output", higher_is_better=False, percent=False),
        Metric("cost_usd", _A.EFFICIENCY, "Cost billed (USD)", "", higher_is_better=False, percent=False),
        Metric(
            "standard_cost_usd",
            _A.EFFICIENCY,
            "Standard cost (USD)",
            "Off-peak price without cache discount",
            higher_is_better=False,
            percent=False,
        ),
    )
}


def retrieval_scores(items: Sequence[Found | None], question: BenchmarkQuestion) -> dict[str, float]:
    """Each piece of gold evidence counts once, at the first place it is found, so repeats earn nothing."""
    gold = question.evidence
    if not gold:
        return {}
    first_rank: dict[int, int] = {}
    for rank, hits in enumerate(gold_hits(items, gold), 1):
        for hit in hits:
            first_rank.setdefault(hit, rank)
    ranks = list(first_rank.values())
    # Two pieces of evidence in one passage share its rank. That can beat the ideal of one per place, hence the cap.
    ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(len(gold), 10) + 1))
    gained = sum(1 / math.log2(rank + 1) for rank in ranks if rank <= 10)
    pages = {(g.paper_id, g.page) for g in gold}
    seen = {(g.paper_id, g.page) for item in items[:10] if item for g in gold if on_gold_page(item, g)}
    found_10 = sum(rank <= 10 for rank in ranks) / len(gold)
    return {
        "recall_5": sum(rank <= 5 for rank in ranks) / len(gold),
        "recall_10": found_10,
        "mrr": 1 / min(ranks) if ranks else 0.0,
        "ndcg_10": min(1.0, gained / ideal),
        "all_found_10": float(found_10 == 1),
        "page_recall_10": len(seen) / len(pages),
    }


def image_scores(items: Sequence[Found | None], question: BenchmarkQuestion) -> dict[str, float]:
    """Apart from passages: a setup that also searches images must not look better or worse for having two lists."""
    gold = [g for g in question.evidence if g.label]
    if not gold:
        return {}
    return {"image_recall_5": len(set().union(*gold_hits(items[:5], gold))) / len(gold)}


def table_scores(items: Sequence[Found | None], question: BenchmarkQuestion) -> dict[str, float]:
    gold = [g for g in question.evidence if g.label and g.label.startswith("Table")]
    if not gold:
        return {}
    with_values = [item for item in items[:10] if item and item.table_values]
    return {"table_values_10": len(set().union(*gold_hits(with_values, gold))) / len(gold)}


def shown_evidence(answer: StoredAnswer, sources: Sources) -> list[Found]:
    """What the writer of the first draft had in front of it."""
    cited = {record.evidence_id: record for record in answer.result.report.evidence} if answer.result.report else {}
    records = (cited.get(i) or sources.record(i) for i in answer.result.evidence_shown)
    return [Found.from_evidence(record) for record in records if record]


def _citation_scores(answer: StoredAnswer, question: BenchmarkQuestion, sources: Sources) -> dict[str, float]:
    report = answer.result.report
    if report is None or not report.claims:
        return {}
    cited_ids = {e for claim in report.claims for e in claim.evidence_ids}
    cited = [record for record in report.evidence if record.evidence_id in cited_ids]
    scores = {"citation_coverage": sum(bool(c.evidence_ids) for c in report.claims) / len(report.claims)}
    checked = [(record.kind.value, quote_is_on_page(record, sources)) for record in cited]
    placed = [(kind, right) for kind, right in checked if right is not None]
    for name, kinds in (("accuracy", {k.value for k in EvidenceKind}), *((k.value, {k.value}) for k in EvidenceKind)):
        if chosen := [right for kind, right in placed if kind in kinds]:
            scores[f"location_{name}"] = sum(chosen) / len(chosen)
    if question.evidence:
        hits = gold_hits([Found.from_evidence(r) for r in cited], question.evidence)
        scores["gold_cited"] = len(set().union(*hits)) / len(question.evidence)
    return scores


def rests_on_reading(claim: Claim, evidence: Iterable[EvidenceRecord]) -> bool:
    """Does the claim cite something that a vision model read from an image?"""
    read = {record.evidence_id for record in evidence if record.interpretation}
    return claim.unconfirmed_reading or not read.isdisjoint(claim.evidence_ids)


def _claim_scores(answer: StoredAnswer, judgement: Judgement | None) -> dict[str, float]:
    report = answer.result.report
    if report is None or (report.claims and (judgement is None or judgement.claims is None)):
        return {}
    if not report.claims:
        return {"unsupported_count": 0.0}
    assert judgement is not None and judgement.claims is not None
    checks = judgement.claims
    bad = sum(check.label is not VerdictLabel.SUPPORTED for check in checks)
    pairs = sum(len(claim.evidence_ids) for claim in report.claims)
    scores = {
        "faithfulness": sum(check.stated_anywhere or check.label is VerdictLabel.SUPPORTED for check in checks)
        / len(checks),
        "unsupported_rate": bad / len(checks),
        "unsupported_count": float(bad),
    }
    reading = {claim.claim_id for claim in report.claims if rests_on_reading(claim, report.evidence)}
    for name, part in (
        ("unsupported_reading_rate", [c for c in checks if c.claim_id in reading]),
        ("unsupported_text_rate", [c for c in checks if c.claim_id not in reading]),
    ):
        if part:
            scores[name] = sum(check.label is not VerdictLabel.SUPPORTED for check in part) / len(part)
    if pairs:
        scores["citation_precision"] = sum(len(check.supporting_ids) for check in checks) / pairs
    return scores


def rule_correctness(answer: StoredAnswer, question: BenchmarkQuestion) -> float | None:
    """Correctness where no judgement is needed. None means a person (or the judge) has to read the answer."""
    report = answer.result.report
    if report is None:
        return 0.0
    if report.status is AnswerStatus.ABSTAINED:
        return float(question.should_abstain)
    # Also for an unanswerable question: a reply that tells something related and says what is missing can be right.
    return None


def _answer_scores(
    answer: StoredAnswer, question: BenchmarkQuestion, judgement: Judgement | None, rating: HumanRating | None
) -> dict[str, float]:
    by_rule = rule_correctness(answer, question)
    if by_rule is not None:
        return dict.fromkeys(("correctness", "completeness", "judge_correctness", "judge_completeness"), by_rule)
    scores = {}
    if rating:
        scores |= {"correctness": rating.correctness, "completeness": rating.completeness}
    if judgement and judgement.grade:
        grade = judgement.grade
        scores["judge_correctness"] = grade.correctness.score
        if grade.rubric:
            scores["judge_completeness"] = sum(item.met for item in grade.rubric) / len(grade.rubric)
    return scores


def _agent_scores(answer: StoredAnswer) -> dict[str, float]:
    result = answer.result
    finished = answer.status is RunStatus.COMPLETED and result.report is not None
    scores = {"completed": float(finished)}
    if result.tool_calls:
        misuse = {ToolErrorCode.INVALID_ARGUMENT.value, ToolErrorCode.NOT_FOUND.value}
        good = sum(call.ok or call.error_code not in misuse for call in result.tool_calls)
        scores["tool_use"] = good / len(result.tool_calls)
    # A call that worked on its second attempt is a recovered fault too.
    retried = sum(call.ok and call.attempts > 1 for call in result.tool_calls)
    errors = [error for error in result.errors if error.code not in NOT_ERRORS]
    if retried + len(errors):
        recovered = retried + sum(error.recovered for error in errors)
        scores["recovery"] = recovered / (retried + len(errors)) if finished else 0.0
    codes = {error.code for error in result.errors}
    scores["budget_refused"] = float("budget" in codes)
    scores["vision_failed"] = float("vision_failed" in codes)
    scores["graph_used"] = float(any(call.tool == "query_graph" for call in result.tool_calls))
    return scores


def _efficiency(answer: StoredAnswer, prices: PriceTable) -> dict[str, float]:
    usage = answer.result.usage
    scores = {
        "latency_s": answer.result.latency_ms / 1000,
        "searches": float(sum(call.tool in SEARCHES for call in answer.result.tool_calls)),
        "llm_calls": float(sum(u.attempts for u in usage)),
        "tokens": float(sum(u.input_tokens + u.output_tokens for u in usage)),
    }
    if (billed := spent(usage)) is not None:
        scores["cost_usd"] = billed
    if (standard := standard_cost(usage, prices)) is not None:
        scores["standard_cost_usd"] = standard
    return scores


def measure(
    answer: StoredAnswer,
    question: BenchmarkQuestion,
    factors: Factors,
    sources: Sources,
    prices: PriceTable,
    judgement: Judgement | None = None,
    rating: HumanRating | None = None,
) -> dict[str, float]:
    scores = _answer_scores(answer, question, judgement, rating) | _agent_scores(answer) | _efficiency(answer, prices)
    report = answer.result.report
    refused = report is not None and report.status is AnswerStatus.ABSTAINED
    scores["correct_refusal" if question.should_abstain else "wrong_refusal"] = float(refused)
    if not factors.multimodal:
        del scores["vision_failed"]
    if not factors.graph:
        del scores["graph_used"]
    if factors.retrieval is not RetrievalFactor.NONE:
        result = answer.result
        passages = [sources.found(item) for item in result.retrieved.chunk_ids]
        scores |= retrieval_scores(passages, question) | table_scores(passages, question)
        if factors.multimodal:
            scores |= image_scores([sources.found(item) for item in result.retrieved.element_ids], question)
        if question.evidence:
            hits = gold_hits(shown_evidence(answer, sources), question.evidence)
            scores["gold_shown"] = len(set().union(*hits)) / len(question.evidence)
        scores |= _citation_scores(answer, question, sources)
        scores |= _claim_scores(answer, judgement)
    return scores
