"""Planner: turns the question into sub-questions and says what evidence each one needs."""

from __future__ import annotations

from typing import Any

from ..contracts.agents import EvidenceNeed, ResearchPlan, SubQuestion
from ..contracts.experiment import Factors
from ..contracts.mcp_tools import PaperSummary, SearchPapersInput
from .context import Scope
from .evidence_pack import fence
from .outputs import PlannedQuestion, PlanOutput

_CATALOGUE_LIMIT = 200


def clean(items: list[str], limit: int) -> list[str]:
    """Drop blanks and repeats from a list written by a model."""
    seen = {text.casefold(): text for item in reversed(items) if (text := " ".join(item.split())[:500])}
    return list(reversed(seen.values()))[:limit]


def available_evidence(factors: Factors) -> str:
    """Tell the planner only about what this condition can use, so that it does not plan for missing tools."""
    lines = ["- text: paragraphs, captions and the plain text of tables"]
    if factors.multimodal:
        lines.append("- table: a table that has to be read cell by cell")
        lines.append("- figure: a diagram, chart or image that has to be looked at")
    if factors.graph:
        lines.append("- graph: verified relationships between papers, models, datasets, tasks and metrics")
    return "\n".join(lines)


async def catalogue(scope: Scope, allowed: list[str] | None) -> list[PaperSummary]:
    found = await scope.try_tool("search_papers", SearchPapersInput(limit=_CATALOGUE_LIMIT))
    papers = found.papers if found else []
    return [p for p in papers if allowed is None or p.paper_id in allowed]


def render_catalogue(papers: list[PaperSummary]) -> str:
    lines = [f"{p.paper_id} ({p.year or 'no year'}) {p.title}" for p in papers]
    return fence("\n".join(lines) or "(the list is not available)", "papers")


def to_plan(
    question: str, output: PlanOutput, papers: list[PaperSummary], factors: Factors, limit: int
) -> ResearchPlan:
    known = {p.paper_id for p in papers}
    usable = {EvidenceNeed.TEXT}
    if factors.multimodal:
        usable |= {EvidenceNeed.TABLE, EvidenceNeed.FIGURE}
    if factors.graph:
        usable.add(EvidenceNeed.GRAPH)

    def convert(number: int, item: PlannedQuestion) -> SubQuestion:
        needs = [need for need in dict.fromkeys(map(EvidenceNeed, item.needs)) if need in usable]
        return SubQuestion(
            sub_question_id=f"sq-{number:02d}",
            text=item.text.strip() or question,
            needs=needs or [EvidenceNeed.TEXT],
            search_queries=clean(item.search_queries, 4) or [item.text.strip() or question],
            entity_names=clean(item.entity_names, 4),
            paper_ids=[p for p in dict.fromkeys(item.paper_ids) if p in known] or None,
            # Only earlier sub-questions can be named, so the dependencies never form a circle.
            depends_on=[f"sq-{n:02d}" for n in dict.fromkeys(item.depends_on) if 1 <= n < number],
        )

    return ResearchPlan(
        question=question,
        sub_questions=[convert(n, item) for n, item in enumerate(output.sub_questions[:limit], start=1)],
        comparison_columns=clean(output.comparison_columns, 8),
        rationale=output.rationale,
    )


def single_question_plan(question: str, rationale: str) -> ResearchPlan:
    return ResearchPlan(
        question=question,
        sub_questions=[
            SubQuestion(
                sub_question_id="sq-01", text=question, needs=[EvidenceNeed.TEXT], search_queries=[question[:500]]
            )
        ],
        rationale=rationale,
    )


async def plan(state: Any, scope: Scope) -> dict[str, Any]:
    question, factors = state["question"], scope.config.factors
    papers = await catalogue(scope, state.get("paper_ids"))
    limit = scope.config.budget.max_subquestions
    output = await scope.ask(
        "planner",
        PlanOutput,
        question=question,
        evidence_types=available_evidence(factors),
        max_subquestions=str(limit),
        papers=render_catalogue(papers),
    )
    result = to_plan(question, output, papers, factors, limit)
    scope.message = f"{len(result.sub_questions)} sub-questions"
    skipped = clean([item.text for item in output.sub_questions[limit:]], 10)
    if skipped:
        await scope.note("plan_cut", f"over the limit of {limit} sub-questions, so not looked up: {' '.join(skipped)}")
    return {"plan": result, "not_searched": skipped}
