"""What the agents ask the model to write.

These shapes are smaller and more forgiving than the contracts: the model uses short numbers and handles, and ordinary
code turns them into contract objects. A model therefore never writes an identifier, a page number or a quotation.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class PlannedQuestion(BaseModel):
    text: str = Field(min_length=1)
    needs: list[Literal["text", "table", "figure", "graph"]] = []
    search_queries: list[str] = []
    entity_names: list[str] = []
    paper_ids: list[str] = []
    depends_on: list[int] = Field(default=[], description="Numbers of earlier sub-questions, counting from 1.")


class PlanOutput(BaseModel):
    sub_questions: list[PlannedQuestion] = Field(min_length=1)
    comparison_columns: list[str] = []
    rationale: str = ""


class QueryOutput(BaseModel):
    search_queries: list[str] = Field(min_length=1)
    entity_names: list[str] = []


class EvidenceOutput(BaseModel):
    relevant: list[str] = Field(default=[], description="Handles such as E3, most useful first.")
    sufficient: bool
    missing: str | None = None
    follow_up_queries: list[str] = []


class ClaimOutput(BaseModel):
    number: int = Field(ge=1, le=999)
    kind: Literal["fact", "number", "comparison", "limitation", "visual", "gap"] = "fact"
    text: str = Field(min_length=1)
    evidence: list[str] = Field(default=[], description="Handles such as E3.")


class SectionOutput(BaseModel):
    heading: str
    claims: list[int]


class CellOutput(BaseModel):
    text: str
    claim: int | None = None


class RowOutput(BaseModel):
    subject: str
    cells: list[CellOutput]


class TableOutput(BaseModel):
    title: str
    columns: list[str] = Field(min_length=1)
    rows: list[RowOutput]


class DraftOutput(BaseModel):
    claims: list[ClaimOutput] = []
    sections: list[SectionOutput] = []
    table: TableOutput | None = None
    abstain: bool = False
    not_answered: str | None = Field(default=None, description="What the evidence does not answer, or null.")


class ClaimChange(BaseModel):
    number: int
    action: Literal["rewrite", "remove"]
    text: str | None = None
    evidence: list[str] = []


class RevisionOutput(BaseModel):
    changes: list[ClaimChange] = []
    new_claims: list[ClaimOutput] = []


class VerdictOutput(BaseModel):
    number: int
    label: Literal["supported", "partial", "unsupported", "contradicted"]
    rationale: str
    suggested_fix: str | None = None


class VerificationOutput(BaseModel):
    verdicts: list[VerdictOutput]


class AgentStep(BaseModel):
    """One step of the single agent."""

    thought: str = ""
    keep: list[str] = Field(default=[], description="Handles from the latest results that are worth keeping.")
    action: str = Field(description="A tool name, or 'finish'.")
    arguments: dict[str, Any] = {}
