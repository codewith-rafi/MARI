"""Why an answer was not fully correct: the first step in the chain that went wrong."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum

from ..contracts.benchmark import BenchmarkQuestion, QuestionType
from ..contracts.experiment import ExperimentConfig, RetrievalFactor
from ..contracts.report import AnswerStatus
from .judge import answer_text
from .matching import Sources, gold_hits
from .metrics import shown_evidence
from .records import StoredAnswer

Key = tuple[str, str]


class Cause(Enum):
    RUN_FAILED = (1, "The run failed")
    ANSWERED_UNANSWERABLE = (2, "Answered a question the papers cannot answer")
    NO_RETRIEVAL = (3, "Answered from memory, without papers")
    NOT_RETRIEVED = (4, "No gold evidence was found")
    NOT_SHOWN = (4.5, "Gold evidence was found but did not reach the writer")
    PARTLY_RETRIEVED = (5, "The writer had only a part of the gold evidence")
    REFUSED_WITH_EVIDENCE = (6, "Declined although the evidence was there")
    NOT_USED = (7, "The writer had the evidence but did not cite it")
    VISUAL_MISREAD = (8, "Cited the right figure or table but answered wrongly")
    MISINTERPRETED = (9, "Cited the right evidence but answered wrongly")

    def __init__(self, order: float, label: str) -> None:
        self.order = order
        self.label = label


@dataclass(frozen=True)
class Failure:
    experiment_id: str
    question_id: str
    question_type: str
    score: float
    cause: Cause
    detail: str
    question: str
    expected: str
    answer: str


def find_cause(
    answer: StoredAnswer, question: BenchmarkQuestion, config: ExperimentConfig, scores: Mapping[str, float],
    sources: Sources,
) -> tuple[Cause, str]:  # fmt: skip
    report = answer.result.report
    if report is None:
        errors = [e for e in answer.result.errors if not e.recovered]
        return Cause.RUN_FAILED, "; ".join(f"{e.node}: {e.code}" for e in errors) or "no report"
    if question.should_abstain:
        return Cause.ANSWERED_UNANSWERABLE, ""
    if config.factors.retrieval is RetrievalFactor.NONE:
        return Cause.NO_RETRIEVAL, "declined" if report.status is AnswerStatus.ABSTAINED else ""
    missing = set(range(len(question.evidence))).difference(
        *gold_hits(shown_evidence(answer, sources), question.evidence)
    )
    places = [
        f"{g.paper_id} p. {g.page} {g.label or ''}".strip() for i, g in enumerate(question.evidence) if i in missing
    ]
    if len(missing) == len(question.evidence):
        retrieved = answer.result.retrieved
        found = [sources.found(item) for item in (*retrieved.chunk_ids[:10], *retrieved.element_ids[:5])]
        if any(gold_hits(found, question.evidence)):
            return Cause.NOT_SHOWN, "; ".join(places)
        return Cause.NOT_RETRIEVED, "; ".join(places)
    if missing:
        return Cause.PARTLY_RETRIEVED, "; ".join(places)
    if report.status is AnswerStatus.ABSTAINED:
        return Cause.REFUSED_WITH_EVIDENCE, report.abstention_reason or ""
    if scores.get("gold_cited", 0) < 1:
        return Cause.NOT_USED, ""
    if question.type in (QuestionType.FIGURE, QuestionType.TABLE):
        return Cause.VISUAL_MISREAD, ""
    return Cause.MISINTERPRETED, ""


def find_failures(
    answers: Mapping[Key, StoredAnswer], questions: Mapping[str, BenchmarkQuestion],
    configs: Mapping[str, ExperimentConfig], scores: Mapping[Key, Mapping[str, float]], sources: Sources, metric: str,
) -> list[Failure]:  # fmt: skip
    failures = []
    for key, answer in sorted(answers.items()):
        score = scores[key].get(metric)
        if score is None or score == 1:
            continue
        question = questions[key[1]]
        cause, detail = find_cause(answer, question, configs[key[0]], scores[key], sources)
        report = answer.result.report
        text = answer_text(report) if report else ""
        failures.append(
            Failure(key[0], key[1], question.type.value, score, cause, detail, question.question,
                    question.expected_answer, text)
        )  # fmt: skip
    return failures
