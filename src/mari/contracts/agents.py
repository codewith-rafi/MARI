"""Agent inputs and outputs, and the LangGraph state they share."""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Any, Literal, TypedDict

from pydantic import Field

from .base import ChunkId, ClaimId, Contract, ElementId, EntityId, EvidenceId, PaperId, SubQuestionId, UtcDatetime
from .evidence import EvidenceRecord, VisualInterpretation
from .experiment import ExperimentConfig
from .graph import GraphPath
from .report import Claim, ClaimVerdict, ComparisonTable, ReportSection, ResearchReport
from .retrieval import RankedIds
from .trace import LLMUsage, RunError, ToolCallRecord


class EvidenceNeed(StrEnum):
    TEXT = "text"
    TABLE = "table"
    FIGURE = "figure"
    GRAPH = "graph"


class SubQuestion(Contract):
    sub_question_id: SubQuestionId
    text: str = Field(min_length=1)
    needs: list[EvidenceNeed] = Field(min_length=1)
    search_queries: list[str] = Field(min_length=1, max_length=4)
    entity_names: list[str] = []
    paper_ids: list[PaperId] | None = None
    depends_on: list[SubQuestionId] = []


class ResearchPlan(Contract):
    """Planner output."""

    question: str
    sub_questions: list[SubQuestion] = Field(min_length=1, max_length=10)
    comparison_columns: list[str] = []
    rationale: str


class EvidenceFindings(Contract):
    """Evidence agent output for one sub-question."""

    sub_question_id: SubQuestionId
    evidence: list[EvidenceRecord] = []
    graph_paths: list[GraphPath] = []
    resolved_entities: list[EntityId] = []
    visual_candidates: list[ElementId] = Field(default=[], description="Figures and tables for the Multimodal agent.")
    retrieved: RankedIds = Field(
        default=RankedIds(), description="Everything found, best first, before the agent chose. For retrieval metrics."
    )
    rankings: list[list[ChunkId]] = Field(
        default=[], description="One ranking for each passage search, best first. Without what only the graph found."
    )
    sufficient: bool
    missing: str | None = None
    follow_up_queries: list[str] = Field(default=[], description="What to search next when not sufficient.")


class MultimodalFindings(Contract):
    """Multimodal agent output for one sub-question."""

    sub_question_id: SubQuestionId
    evidence: list[EvidenceRecord] = []
    interpretations: list[VisualInterpretation] = []
    retrieved: list[ElementId] = Field(default=[], description="Every figure and table found, best first.")
    rankings: list[list[ElementId]] = Field(default=[], description="One ranking for each figure and table search.")


class DraftReport(Contract):
    """Synthesis output. The full report is assembled from it by a deterministic node."""

    claims: list[Claim] = []
    sections: list[ReportSection] = []
    tables: list[ComparisonTable] = []
    abstain: bool = False
    abstention_reason: str | None = Field(
        default=None, description="Without ``abstain``: the part of the question that the evidence does not answer."
    )
    left_out: int = Field(default=0, ge=0, description="Statements taken out because the papers do not support them.")
    over_limit: int = Field(default=0, ge=0, description="Statements beyond the largest number an answer may have.")
    notes: list[str] = Field(default=[], description="Parts of the system that did not work while searching.")


class VerificationResult(Contract):
    """Verification output. ``revise`` lists the claims to send back to Synthesis."""

    verdicts: list[ClaimVerdict]
    revise: list[ClaimId] = []


class ReviewAction(StrEnum):
    APPROVE = "approve"
    REVISE = "revise"
    REJECT = "reject"


class ClaimEdit(Contract):
    claim_id: ClaimId
    action: Literal["keep", "remove", "rewrite"]
    text: str | None = None


class HumanReview(Contract):
    """Sent by the interface; becomes the resume value of LangGraph's ``interrupt``."""

    action: ReviewAction
    comment: str | None = None
    edits: list[ClaimEdit] = []
    draft_version: int | None = Field(
        default=None, description="The version the person saw. Another current version is refused with 409."
    )


class SharedDraft(Contract):
    """The work of a run up to its first draft, so that E5 and E6 can continue from the same one.

    ``usage`` keeps its call ids in both answers. Money is counted once for each call id.
    """

    draft_id: str
    question: str
    base_experiment_id: str
    config_hashes: dict[str, str] = Field(description="Of every condition that may continue from this draft.")
    plan: ResearchPlan | None = None
    findings: dict[SubQuestionId, EvidenceFindings] = {}
    visual_findings: dict[SubQuestionId, MultimodalFindings] = {}
    draft: DraftReport
    usage: list[LLMUsage] = []
    tool_calls: list[ToolCallRecord] = []
    errors: list[RunError] = []
    versions: dict[str, str] = {}
    latency_ms: float = Field(ge=0)
    created_at: UtcDatetime


# --- State -----------------------------------------------------------------------------------------------------------


def merge_by_key(left: dict[str, Any] | None, right: dict[str, Any] | None) -> dict[str, Any]:
    """Union of two maps; the right side wins. Safe for parallel branches because keys are content-derived."""
    return {**(left or {}), **(right or {})}


def merge_evidence(
    left: dict[str, EvidenceRecord] | None, right: dict[str, EvidenceRecord] | None
) -> dict[str, EvidenceRecord]:
    """Like ``merge_by_key``, but a branch without an interpretation never erases one that has it."""
    merged = dict(left or {})
    for key, record in (right or {}).items():
        known = merged.get(key)
        if known is None or record.interpretation is not None or known.interpretation is None:
            merged[key] = record
    return merged


def append(left: list[Any] | None, right: list[Any] | None) -> list[Any]:
    return [*(left or []), *(right or [])]


class ResearchState(TypedDict, total=False):
    """State of one run. Keys with a reducer may be written by parallel branches; the others have one writer."""

    # Set once, at the start
    run_id: str
    question: str
    paper_ids: list[PaperId] | None
    config: ExperimentConfig
    require_review: bool

    # Planner
    plan: ResearchPlan

    # Evidence and Multimodal, in parallel per sub-question
    evidence: Annotated[dict[EvidenceId, EvidenceRecord], merge_evidence]
    graph_paths: Annotated[list[GraphPath], append]
    findings: Annotated[dict[SubQuestionId, EvidenceFindings], merge_by_key]
    visual_findings: Annotated[dict[SubQuestionId, MultimodalFindings], merge_by_key]
    evidence_round: int

    # Synthesis, Verification, human review
    draft: DraftReport
    verification: VerificationResult
    revision: int
    review: HumanReview | None
    report: ResearchReport

    # Trace
    usage: Annotated[list[LLMUsage], append]
    tool_calls: Annotated[list[ToolCallRecord], append]
    errors: Annotated[list[RunError], append]


class SubQuestionTask(TypedDict):
    """Payload of the ``Send`` that starts one Evidence or Multimodal branch."""

    run_id: str
    config: ExperimentConfig
    sub_question: SubQuestion
    visual_candidates: list[ElementId]
    paper_ids: list[PaperId] | None  # restriction set by the user for the whole run
    previous: EvidenceFindings | None  # what an earlier round found for this sub-question
    dependencies: list[EvidenceFindings]  # findings of the sub-questions in ``depends_on``
