"""Multimodal agent: finds the figures and tables for one sub-question and has the vision model read them."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import Any

from ..contracts.agents import EvidenceNeed, MultimodalFindings, SubQuestion
from ..contracts.base import PaperId
from ..contracts.documents import DocumentElement
from ..contracts.evidence import EvidenceRecord
from ..contracts.experiment import ExperimentConfig
from ..contracts.mcp_tools import GetVisualInput
from ..contracts.retrieval import RetrievalFilter, VisualSearchRequest
from ..providers.llm import LLMError
from .context import BudgetExceeded, Scope, is_fatal
from .evidence_pack import fuse, visual_record

_VISUALS_PER_SUBQUESTION = 2
_VISUAL_NEEDS = {EvidenceNeed.FIGURE: "figure", EvidenceNeed.TABLE: "table"}


def visual_search(
    config: ExperimentConfig, query: str, kinds: Sequence[str], paper_ids: Sequence[PaperId] | None
) -> VisualSearchRequest:
    return VisualSearchRequest(
        query=query[:2000],
        kinds=list(kinds) or ["figure", "table"],
        top_k=config.retrieval.visual_top_k,
        filter=RetrievalFilter(paper_ids=list(paper_ids) if paper_ids else None),
    )


def wants_visuals(sub_question: SubQuestion, candidates: Sequence[str]) -> bool:
    return bool(candidates) or any(need in _VISUAL_NEEDS for need in sub_question.needs)


def record_limit(config: ExperimentConfig) -> int:
    """No single table may fill the evidence budget."""
    return config.budget.max_evidence_tokens // 4


async def read_visual(scope: Scope, element: DocumentElement, question: str) -> EvidenceRecord | None:
    """None when the reading failed or when the image does not answer the question."""
    try:
        reading = await scope.look(element, question)
    except (LLMError, BudgetExceeded) as error:
        if is_fatal(error):
            raise
        code = error.code if isinstance(error, LLMError) else "budget"
        await scope.note(code, f"{element.element_id} was not read: {error}")
        return None
    # A reading that failed is not the same as a figure without the answer, and only the first is a fault.
    if not reading.answerable:
        return None
    return visual_record(element, reading.interpretation, record_limit(scope.config))


async def interpret_visuals(task: Any, scope: Scope) -> dict[str, Any]:
    sub_question: SubQuestion = task["sub_question"]
    kinds = [_VISUAL_NEEDS[need] for need in sub_question.needs if need in _VISUAL_NEEDS]
    elements: dict[str, DocumentElement] = {}
    rankings: list[list[str]] = []
    if kinds:
        request = visual_search(scope.config, sub_question.text, kinds, task.get("paper_ids"))
        found = await scope.try_tool("search_visuals", request)
        if found is not None:
            elements = {r.element.element_id: r.element for r in found.results}
            rankings.append([r.element.element_id for r in found.results])
    searched = list(rankings)
    rankings.append(list(task["visual_candidates"]))
    chosen = fuse(rankings, scope.config.retrieval.rrf_k)[:_VISUALS_PER_SUBQUESTION]
    for element_id in chosen:
        if element_id not in elements:
            answer = await scope.try_tool("get_visual", GetVisualInput(element_id=element_id))
            if answer is not None:
                elements[element_id] = answer.element
    records = await asyncio.gather(
        *(read_visual(scope, elements[e], sub_question.text) for e in chosen if e in elements)
    )
    evidence = [r for r in records if r is not None]
    scope.message = f"{len(evidence)} of {len(chosen)} figures and tables gave an answer"
    findings = MultimodalFindings(
        sub_question_id=sub_question.sub_question_id,
        evidence=evidence,
        interpretations=[r.interpretation for r in evidence if r.interpretation],
        retrieved=fuse(rankings, scope.config.retrieval.rrf_k),
        rankings=searched,
    )
    return {
        "visual_findings": {sub_question.sub_question_id: findings},
        "evidence": {r.evidence_id: r for r in evidence},
    }
