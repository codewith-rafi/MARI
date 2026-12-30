"""Answers. Every sentence shown to the reader is a Claim, and every claim is checked on its own."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Self

from pydantic import Field, model_validator

from .base import ClaimId, Contract, ElementId, EvidenceId, PaperId, Score01
from .evidence import EvidenceRecord


class ClaimKind(StrEnum):
    FACT = "fact"
    NUMBER = "number"
    COMPARISON = "comparison"
    LIMITATION = "limitation"
    VISUAL = "visual"
    GAP = "gap"  # a candidate research gap: a hypothesis, always displayed as one


class Claim(Contract):
    claim_id: ClaimId
    kind: ClaimKind
    text: str = Field(min_length=1, description="One self-contained statement.")
    evidence_ids: list[EvidenceId] = Field(description="Empty only for the no-retrieval baseline E0.")
    unconfirmed_reading: bool = Field(
        default=False,
        description="The claim rests on a value that only the vision model read from an image. Always shown with it.",
    )


class VerdictLabel(StrEnum):
    SUPPORTED = "supported"
    PARTIAL = "partial"
    UNSUPPORTED = "unsupported"
    CONTRADICTED = "contradicted"


class VerificationCheck(StrEnum):
    CITATION_EXISTS = "citation_exists"
    QUOTE_IN_SOURCE = "quote_in_source"
    NUMBERS_IN_EVIDENCE = "numbers_in_evidence"
    ENTAILMENT = "entailment"  # the only check that uses the LLM


class CheckResult(Contract):
    check: VerificationCheck
    passed: bool | None = Field(description="None when the check could not be made. That never counts as passed.")
    detail: str | None = None


class ClaimVerdict(Contract):
    claim_id: ClaimId
    label: VerdictLabel
    checks: list[CheckResult] = Field(min_length=1)
    rationale: str
    suggested_fix: str | None = None

    @model_validator(mode="after")
    def _label_follows_checks(self) -> Self:
        if self.label is VerdictLabel.SUPPORTED and not all(check.passed for check in self.checks):
            raise ValueError("a claim with a failed or missing check cannot be marked supported")
        return self


class ReportSection(Contract):
    heading: str
    claim_ids: list[ClaimId] = Field(min_length=1)


class CellState(StrEnum):
    VALUE = "value"
    NOT_REPORTED = "not_reported"  # nothing was found in the papers
    NOT_SUPPORTED = "not_supported"  # there was a value, and it failed its check
    REMOVED_IN_REVIEW = "removed_in_review"  # a person took it out


class ComparisonCell(Contract):
    text: str
    claim_id: ClaimId | None = Field(default=None, description="Set exactly when the cell shows a value.")
    state: CellState = CellState.VALUE

    @model_validator(mode="before")
    @classmethod
    def _state_of_an_empty_cell(cls, data: Any) -> Any:
        if isinstance(data, dict) and data.get("claim_id") is None and "state" not in data:
            return {**data, "state": CellState.NOT_REPORTED}
        return data


class ComparisonRow(Contract):
    subject: str
    paper_id: PaperId | None = None
    cells: list[ComparisonCell]


class ComparisonTable(Contract):
    title: str
    columns: list[str] = Field(min_length=1)
    rows: list[ComparisonRow]

    @model_validator(mode="after")
    def _rectangular(self) -> Self:
        if any(len(row.cells) != len(self.columns) for row in self.rows):
            raise ValueError("every row needs one cell per column")
        return self


class VisualExplanation(Contract):
    element_id: ElementId
    claim_ids: list[ClaimId] = Field(min_length=1)


class AnswerStatus(StrEnum):
    ANSWERED = "answered"
    PARTIAL = "partial"
    ABSTAINED = "abstained"


class ResearchReport(Contract):
    """The structured answer. The interface and the exporters render prose from it; nothing else is displayed."""

    question: str
    status: AnswerStatus
    abstention_reason: str | None = Field(
        default=None, description="Why there is no answer or, when partial, what the evidence does not cover."
    )
    claims: list[Claim] = []
    verdicts: list[ClaimVerdict] = []
    sections: list[ReportSection] = []
    tables: list[ComparisonTable] = []
    visuals: list[VisualExplanation] = []
    evidence: list[EvidenceRecord] = []
    left_out: int = Field(default=0, ge=0, description="Drafted statements that are not shown, for whatever reason.")
    notes: list[str] = Field(default=[], description="What else the reader has to know, such as parts not searched.")
    confidence: Score01 | None = Field(default=None, description="Share of claims labelled supported, when verified.")

    @model_validator(mode="after")
    def _closed(self) -> Self:
        """No dangling references: the report can be checked and rendered on its own."""
        if self.status is AnswerStatus.ABSTAINED:
            if not self.abstention_reason:
                raise ValueError("an abstention must say why")
        elif not self.claims:
            raise ValueError("an answer needs at least one claim")
        claims = {claim.claim_id for claim in self.claims}
        evidence = {record.evidence_id for record in self.evidence}
        if len(claims) != len(self.claims):
            raise ValueError("duplicate claim ids")
        used = {c for section in self.sections for c in section.claim_ids}
        used |= {c for visual in self.visuals for c in visual.claim_ids}
        used |= {cell.claim_id for t in self.tables for row in t.rows for cell in row.cells if cell.claim_id}
        used |= {verdict.claim_id for verdict in self.verdicts}
        if missing := used - claims:
            raise ValueError(f"unknown claims: {sorted(missing)}")
        cited = {e for claim in self.claims for e in claim.evidence_ids}
        if missing := cited - evidence:
            raise ValueError(f"unknown evidence: {sorted(missing)}")
        return self
