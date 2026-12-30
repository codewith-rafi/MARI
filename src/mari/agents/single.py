"""The single agent (condition S1): one role that plans, searches, looks at figures, writes and checks.

It gets the same tools, retrieval settings, evidence budget and limits as the five roles. Only the organisation of the
work differs: one agent decides on one action at a time, with its whole history in view.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from typing import Any

from pydantic import ValidationError

from ..contracts.agents import EvidenceFindings, MultimodalFindings
from ..contracts.base import PaperId
from ..contracts.documents import DocumentElement
from ..contracts.evidence import EvidenceRecord
from ..contracts.experiment import Factors
from ..contracts.graph import GraphPath, GraphQuery
from ..contracts.mcp_tools import ResolveEntityInput, SearchPapersInput
from ..contracts.retrieval import RankedIds
from ..mcp_server.client import ToolClient, ToolFailure
from ..providers.llm import LLMError
from .context import BudgetExceeded, RunFailed, Scope, is_fatal, is_transient
from .evidence import KEPT_WITHOUT_A_JUDGEMENT, restrict_graph, search_request
from .evidence_pack import EvidencePack, build_pack, fence, fuse, with_source, within
from .multimodal import read_visual, visual_search
from .outputs import AgentStep
from .planner import catalogue, render_catalogue

FINISH = "finish"
_LOOK = "look_at_visual"
_READING_TOKENS = 6000

# Arguments the agent may choose. The experiment sets the others, as it does for the five roles.
_ARGUMENTS: dict[str, tuple[str, ...]] = {
    "search_papers": ("query", "year_from", "year_to"),
    "search_passages": ("query", "paper_ids"),
    "resolve_entity": ("name", "types"),
    "query_graph": ("kind", "entity_ids", "relations", "max_hops"),
    "search_visuals": ("query", "kinds", "paper_ids"),
    _LOOK: ("element_id", "question"),
}


def allowed_actions(factors: Factors) -> list[str]:
    names = ["search_papers", "search_passages"]
    if factors.graph:
        names += ["resolve_entity", "query_graph"]
    if factors.multimodal:
        names += ["search_visuals", _LOOK]
    return names


def describe_tools(tools: ToolClient, factors: Factors) -> str:
    """Built from what the MCP server advertises, not from a copy kept here."""
    lines = []
    for name in allowed_actions(factors):
        if name == _LOOK:
            lines.append(f"- {_LOOK}(element_id, question): have a figure or table read from its image.")
            continue
        tool = tools.tools[name]
        offered = tool.input_schema.get("properties", {})
        definitions = tool.input_schema.get("$defs", {})
        shown = []
        for argument in _ARGUMENTS[name]:
            schema = json.dumps(offered.get(argument, {}))
            choices = [d["enum"] for key, d in definitions.items() if f'/{key}"' in schema and "enum" in d]
            shown.append(f"{argument}: one or more of {choices[0]}" if choices else argument)
        lines.append(f"- {name}({', '.join(shown)}): {tool.description}")
    return "\n".join([*lines, f"- {FINISH}(): stop searching and write the answer."])


class Found:
    """The result of one action: a line for the log, and records the agent can keep."""

    def __init__(
        self,
        summary: str,
        records: Sequence[EvidenceRecord] = (),
        paths: Sequence[GraphPath] = (),
        chunk_ids: Sequence[str] = (),
        element_ids: Sequence[str] = (),
    ) -> None:
        self.summary = summary
        self.records = list(records)
        self.paths = list(paths)
        self.ranked = RankedIds(chunk_ids=list(chunk_ids), element_ids=list(element_ids))


def _papers(arguments: dict[str, Any], only: Sequence[PaperId] | None) -> list[PaperId] | None:
    chosen = arguments.get("paper_ids") or None
    if only is None or chosen is None:
        return list(only) if only is not None else chosen
    return [p for p in chosen if p in only] or list(only)


async def act(scope: Scope, step: AgentStep, only: Sequence[PaperId] | None) -> Found:
    """Run one action. Wrong arguments come back as a message the agent can learn from."""
    config, name = scope.config, step.action
    if name not in allowed_actions(config.factors):
        return Found(f"There is no action '{name}'.")
    given = {k: v for k, v in step.arguments.items() if k in _ARGUMENTS[name] and v is not None}

    if name == _LOOK:
        got = await scope.tool("get_visual", {"element_id": given.get("element_id")})
        element: DocumentElement = got.element
        if only is not None and element.paper_id not in only:
            return Found(f"{element.element_id} is not in the papers that the user chose: {', '.join(only)}.")
        record = await read_visual(scope, element, str(given.get("question") or "What does it show?"))
        if record is None:
            return Found(
                f"{element.element_id} gave no evidence: it does not answer the question, it could not be read, or the "
                "limit of readings is reached."
            )
        return Found(f"{element.label or element.element_id} was read.", [record])

    request: Any
    if name == "search_passages":
        request = search_request(config, str(given.get("query") or ""), _papers(given, only))
        found = await scope.tool(name, request)
        records = [EvidenceRecord.from_chunk(r.chunk) for r in found.results]
        return Found(f"{len(records)} passages.", records, chunk_ids=[r.chunk.chunk_id for r in found.results])
    if name == "search_visuals":
        request = visual_search(config, str(given.get("query") or ""), given.get("kinds") or [], _papers(given, only))
        found = await scope.tool(name, request)
        lines = [
            f"{r.element.element_id}: {(r.element.caption or r.element.label or 'no caption')[:200]}"
            for r in found.results
        ]
        return Found(
            "Figures and tables found:\n" + (fence("\n".join(lines), "captions") if lines else "(none)"),
            element_ids=[r.element.element_id for r in found.results],
        )
    if name == "query_graph":
        request = GraphQuery.model_validate({**given, "limit": config.retrieval.graph_limit})
        request.max_hops = min(request.max_hops, config.retrieval.graph_max_hops)
        found = restrict_graph(await scope.tool(name, request), only)
        return Found(f"{len(found.paths)} relationships.", found.evidence, found.paths)
    if name == "resolve_entity":
        found = await scope.tool(name, ResolveEntityInput.model_validate({**given, "limit": 3}))
        matches = "; ".join(f"{m.entity.entity_id} ({m.entity.name})" for m in found.matches)
        return Found("Matches: " + (fence(matches, "entities") if matches else "none"))
    found = await scope.tool("search_papers", SearchPapersInput.model_validate({**given, "limit": 30}))
    papers = [p for p in found.papers if only is None or p.paper_id in only]
    lines = [f"{p.paper_id} ({p.year or 'no year'}) {p.title}" for p in papers]
    return Found(f"{len(papers)} papers:\n" + (fence("\n".join(lines), "papers") if lines else "(none)"))


async def _decide(scope: Scope, **values: str) -> AgentStep:
    """A connection problem gets one more attempt, as it does for the planner and the writer."""
    try:
        return await scope.ask("single_agent", AgentStep, gathering=True, **values)
    except LLMError as error:
        if not is_transient(error):
            raise
    await asyncio.sleep(1)
    return await scope.ask("single_agent", AgentStep, gathering=True, **values)


def _step_id(number: int) -> str:
    return f"sq-{number:02d}"


async def agent_step(state: Any, scope: Scope) -> dict[str, Any]:
    """One decision and one action. The graph repeats this node until the agent finishes or a limit is reached.

    What each step found is filed on its own, as the findings of a sub-question are. The evidence for the writer and the
    retrieval scores are then put together in the same way as for the five roles.
    """
    log: list[str] = state.get("agent_log") or []
    findings: dict[str, EvidenceFindings] = state.get("findings") or {}
    visual: dict[str, MultimodalFindings] = state.get("visual_findings") or {}
    latest: EvidenceFindings | None = state.get("agent_latest")
    only: list[PaperId] | None = state.get("paper_ids")
    number = len(log) + 1

    pack = build_pack(findings, visual, scope.config.budget.max_evidence_tokens)
    kept = {r.evidence_id for f in findings.values() for r in f.evidence}
    fresh = EvidencePack(within(latest.evidence, _READING_TOKENS) if latest else [], prefix="N")  # N for new
    fresh.paths = with_source(latest.graph_paths, fresh.by_id) if latest else []
    shown = pack.render()
    if pack.cut:
        shown += f"\n\n{pack.cut} more kept items do not fit. The writer of the answer will not see them either."
    papers = "(shown in your first step; use search_papers to look one up)"
    if not log:
        papers = render_catalogue(await catalogue(scope, only))
    # Without a decision, the best results are kept, as the evidence agent does when its choice fails.
    ids = [r.evidence_id for r in latest.evidence[:KEPT_WITHOUT_A_JUDGEMENT]] if latest else []
    records = {r.evidence_id: r for r in latest.evidence} if latest else {}
    step: AgentStep | None = None
    broke: LLMError | None = None
    try:
        assert scope.context.tools is not None
        step = await _decide(
            scope,
            question=state["question"],
            tools=describe_tools(scope.context.tools, scope.config.factors),
            papers=papers,
            log="\n".join(log) or "(nothing yet)",
            kept=shown,
            latest=fresh.render() if fresh.records else "(nothing new)",
            left=scope.meter.left(),
        )
        ids, _ = fresh.resolve(step.keep)  # only new items: a kept one has another letter
    except BudgetExceeded as limit:
        await scope.note("budget", str(limit))
    except LLMError as error:
        if is_fatal(error):
            raise
        broke = error
        await scope.note(error.code, f"the search ended early: {error}")

    done = step is None or step.action == FINISH
    if step is None:
        line, found = f"{number}. (no decision)", Found("The search ended, and the best new results were kept.")
    else:
        arguments = json.dumps(step.arguments, ensure_ascii=False)[:300]
        thought = f"{' '.join(step.thought.split())[:200]} " if step.thought.strip() else ""
        line, found = f"{number}. {thought}{step.action}({arguments})", Found("Search finished.")
    if step is not None and not done:
        try:
            found = await act(scope, step, only)
        except ToolFailure as failure:
            # An argument the agent got wrong is its own mistake to correct, but a service that is down is recorded.
            if failure.code.retryable:
                await scope.note(f"tool_{failure.code.value.lower()}", f"{step.action}: {failure}")
            found = Found(f"Error: {str(failure)[:300]}")
        except ValidationError as error:
            found = Found(f"Error: wrong arguments. {'; '.join(e['msg'] for e in error.errors()[:3])}")
        except BudgetExceeded as limit:
            await scope.note("budget", str(limit))
            found, done = Found(f"Stopped: {limit}."), True

    text = [records[i] for i in ids if records[i].interpretation is None]
    chunk_rankings = [found.ranked.chunk_ids] if step is not None and step.action == "search_passages" else []
    if done and not any(c.tool == "search_passages" and c.ok for c in scope.meter.tool_calls):
        # The five roles always search for the question itself, so an end without any search does it here.
        searched = await scope.try_tool("search_passages", search_request(scope.config, state["question"], only))
        if searched is not None:
            chunk_rankings.append([r.chunk.chunk_id for r in searched.results])
            text += [EvidenceRecord.from_chunk(r.chunk) for r in searched.results[:KEPT_WITHOUT_A_JUDGEMENT]]
            found.summary += " The question itself was searched."
    text = [r for r in {r.evidence_id: r for r in text}.values() if r.evidence_id not in kept]
    kept |= {r.evidence_id for r in text}
    # A figure costs a model call to read, so its reading is kept without asking.
    looked = [r for r in found.records if r.interpretation is not None]
    searched_text = any(c.tool == "search_passages" and c.ok for c in scope.meter.tool_calls)
    if broke is not None and searched_text and not (kept or looked or any(v.evidence for v in visual.values())):
        # The model broke down before it kept anything. That says nothing about what the papers contain.
        raise RunFailed("search_incomplete", f"The search broke down before anything was found: {broke}")
    paths = with_source(latest.graph_paths, kept) if latest else []
    element_rankings = [found.ranked.element_ids] if step is not None and step.action == "search_visuals" else []
    key = _step_id(number)
    scope.message = step.action if step is not None else "ended early"
    return {
        "agent_log": [f"{line} -> {found.summary}"],
        "agent_latest": EvidenceFindings(
            sub_question_id=key,
            evidence=[r for r in found.records if r.interpretation is None and r.evidence_id not in kept],
            graph_paths=found.paths,
            sufficient=False,
        ),
        "agent_done": done,
        "findings": {
            key: EvidenceFindings(
                sub_question_id=key,
                evidence=text,
                graph_paths=paths,
                retrieved=RankedIds(chunk_ids=fuse(chunk_rankings)),
                rankings=chunk_rankings,
                sufficient=done,
            )
        },
        "visual_findings": {
            key: MultimodalFindings(
                sub_question_id=key,
                evidence=looked,
                interpretations=[r.interpretation for r in looked if r.interpretation],
                retrieved=fuse(element_rankings),
                rankings=element_rankings,
            )
        },
        "evidence": {r.evidence_id: r for r in [*text, *looked]},
        "graph_paths": paths,
    }
