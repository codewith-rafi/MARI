"""Benchmark questions and stored experiment results."""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Self

from pydantic import BeforeValidator, Field, model_validator

from .agents import DraftReport, VerificationResult
from .base import Contract, ElementId, EvidenceId, PaperId, Score01, UtcDatetime
from .labels import normalise_label
from .report import ResearchReport
from .retrieval import RankedIds
from .trace import LLMUsage, RunError, RunManifest, ToolCallRecord

Label = Annotated[str, BeforeValidator(normalise_label)]


class QuestionType(StrEnum):
    TEXT = "text"
    TABLE = "table"
    FIGURE = "figure"
    CROSS_PAPER = "cross_paper"
    MULTI_HOP = "multi_hop"
    UNANSWERABLE = "unanswerable"


class Split(StrEnum):
    DEV = "dev"  # prompts and retrieval settings may be tuned on these
    TEST = "test"


class ReviewStatus(StrEnum):
    DRAFT = "draft"
    APPROVED = "approved"
    REJECTED = "rejected"


class GoldEvidence(Contract):
    """Where the answer is. Tied to the PDF, not to our parser, so re-chunking never breaks the benchmark."""

    paper_id: PaperId
    page: int = Field(ge=1)
    label: Label | None = None
    quote: str | None = None

    @model_validator(mode="after")
    def _locatable(self) -> Self:
        if self.label is None and not self.quote:
            raise ValueError("gold evidence needs a quote, or a figure/table label")
        return self


class GoldRelation(Contract):
    source: str
    relation: str
    target: str


class BenchmarkQuestion(Contract):
    question_id: str = Field(pattern=r"^[a-z0-9-]{1,40}$")
    split: Split
    type: QuestionType
    question: str
    expected_answer: str
    rubric: list[str] = []
    paper_ids: list[PaperId] = []
    evidence: list[GoldEvidence] = []
    relations: list[GoldRelation] = []
    should_abstain: bool = False
    review: ReviewStatus = ReviewStatus.DRAFT
    reviewer: str | None = None

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.should_abstain != (self.type is QuestionType.UNANSWERABLE):
            raise ValueError("should_abstain is true exactly for unanswerable questions")
        if not self.should_abstain and not self.evidence:
            raise ValueError("an answerable question needs gold evidence")
        if self.review is ReviewStatus.APPROVED and not self.reviewer:
            raise ValueError("an approved question names the person who checked it")
        return self


class QuestionResult(Contract):
    """One question answered under one condition. Raw output only: scores are computed later and kept apart."""

    question_id: str
    run_id: str
    manifest: RunManifest
    report: ResearchReport | None
    retrieved: RankedIds
    usage: list[LLMUsage] = []
    tool_calls: list[ToolCallRecord] = []
    errors: list[RunError] = []
    first_draft: DraftReport | None = None
    first_verification: VerificationResult | None = None
    verification: VerificationResult | None = None
    evidence_shown: list[EvidenceId] = []
    shared_draft_id: str | None = None
    latency_ms: float = Field(ge=0)
    finished_at: UtcDatetime


class HumanRating(Contract):
    """Raters see a random code instead of the condition."""

    blind_code: str
    question_id: str
    rater: str
    correctness: Score01
    completeness: Score01
    abstained_correctly: bool | None = None
    comment: str | None = None
    wrong_elements: list[ElementId] = []
