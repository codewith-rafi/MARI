"""HTTP API models. The interface's TypeScript types are generated from these through OpenAPI."""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Literal

from pydantic import Field

from .agents import DraftReport, HumanReview, ResearchPlan, VerificationResult
from .base import Contract, EvidenceId, PaperId, UtcDatetime
from .documents import DocumentElement, PageInfo
from .graph import GraphEdge, GraphEntity
from .mcp_tools import PaperSummary
from .report import AnswerStatus, ResearchReport
from .trace import AgentRole, LLMUsage, RunError, RunManifest, ToolCallRecord


class RunStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    AWAITING_REVIEW = "awaiting_review"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"

    @property
    def finished(self) -> bool:
        return self in (RunStatus.COMPLETED, RunStatus.FAILED, RunStatus.CANCELLED)


class CreateRunRequest(Contract):
    question: str = Field(min_length=5, max_length=2000)
    paper_ids: list[PaperId] | None = Field(default=None, description="Restrict the run to these papers.")
    experiment_id: str = "E6"
    require_review: bool = False


class RunTotals(Contract):
    llm_calls: int = 0
    tool_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = None
    latency_ms: float = 0


class RunSummary(Contract):
    run_id: str
    question: str
    experiment_id: str
    status: RunStatus
    created_at: UtcDatetime
    finished_at: UtcDatetime | None = None
    totals: RunTotals = RunTotals()
    answer_status: AnswerStatus | None = Field(default=None, description="None until there is a report.")


class RunDetail(RunSummary):
    plan: ResearchPlan | None = None
    report: ResearchReport | None = None
    manifest: RunManifest | None = None
    usage: list[LLMUsage] = []
    tool_calls: list[ToolCallRecord] = []
    errors: list[RunError] = []
    draft_version: int = Field(default=0, description="Grows with every draft. A review names the one it is about.")
    first_draft: DraftReport | None = Field(default=None, description="As written, before any check or revision.")
    first_verification: VerificationResult | None = Field(default=None, description="The verdicts on ``first_draft``.")
    verification: VerificationResult | None = Field(
        default=None, description="The last verdicts, including those on statements that were left out."
    )
    evidence_shown: list[EvidenceId] = Field(default=[], description="What the writer of the answer saw, in order.")
    shared_draft_id: str | None = Field(default=None, description="Set when two conditions continue from one draft.")


class RunList(Contract):
    runs: list[RunSummary]
    total: int


class ReviewRequest(HumanReview):
    """Accepted only while the run is ``awaiting_review``."""


# --- Server-sent events: GET /api/runs/{run_id}/events ---------------------------------------------------------------


class EventBase(Contract):
    seq: int = Field(ge=1, description="Also sent as the SSE id, so a client can resume with Last-Event-ID.")
    run_id: str
    at: UtcDatetime


class StatusEvent(EventBase):
    type: Literal["status"] = "status"
    status: RunStatus


class StepEvent(EventBase):
    type: Literal["step"] = "step"
    role: AgentRole
    node: str
    state: Literal["started", "finished", "retrying", "failed"]
    sub_question_id: str | None = None
    message: str = ""


class PlanEvent(EventBase):
    type: Literal["plan"] = "plan"
    plan: ResearchPlan


class ToolEvent(EventBase):
    type: Literal["tool"] = "tool"
    call: ToolCallRecord


class ReportEvent(EventBase):
    type: Literal["report"] = "report"
    report: ResearchReport


class ErrorEvent(EventBase):
    type: Literal["error"] = "error"
    error: RunError


RunEvent = Annotated[
    StatusEvent | StepEvent | PlanEvent | ToolEvent | ReportEvent | ErrorEvent, Field(discriminator="type")
]


# --- Papers, graph, experiments --------------------------------------------------------------------------------------


class PaperDetail(PaperSummary):
    landing_page: str | None = None
    derivatives_allowed: bool = True
    page_info: list[PageInfo]
    visuals: list[DocumentElement]


class PaperList(Contract):
    papers: list[PaperSummary]
    total: int


class PageContent(Contract):
    """For the 'show what was parsed' overlay next to the original page."""

    paper_id: PaperId
    page: PageInfo
    elements: list[DocumentElement]


class GraphView(Contract):
    entities: list[GraphEntity]
    edges: list[GraphEdge]


class MetricEstimate(Contract):
    metric: str
    group: str = "all"
    n: int = Field(ge=0)
    value: float
    ci_low: float | None = None
    ci_high: float | None = None


class PairedDifference(Contract):
    """Paired bootstrap over questions: ``experiment_id`` minus ``baseline_id``."""

    metric: str
    experiment_id: str
    baseline_id: str
    n: int = Field(ge=0)
    difference: float
    ci_low: float
    ci_high: float


class ExperimentSummary(Contract):
    experiment_id: str
    name: str
    tests: str
    compare_with: str | None
    questions_done: int
    metrics: list[MetricEstimate] = []


class ExperimentOverview(Contract):
    experiments: list[ExperimentSummary]
    differences: list[PairedDifference] = []


class ServiceHealth(Contract):
    name: str
    ok: bool
    detail: str | None = None


class HealthResponse(Contract):
    ok: bool
    version: str
    services: list[ServiceHealth]


class ApiError(Contract):
    code: str
    message: str
