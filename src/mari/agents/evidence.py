"""Evidence agent: searches for one sub-question, follows the knowledge graph, and judges what it found."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from itertools import chain, zip_longest
from typing import Any

from ..contracts.agents import EvidenceFindings, EvidenceNeed, SubQuestion
from ..contracts.base import EntityId, PaperId
from ..contracts.documents import Chunk
from ..contracts.evidence import EvidenceRecord
from ..contracts.experiment import ExperimentConfig, RetrievalFactor
from ..contracts.graph import RESULT_FILTERS, GraphPath, GraphQuery, GraphQueryKind
from ..contracts.mcp_tools import QueryGraphOutput, ResolveEntityInput
from ..contracts.retrieval import RankedIds, RetrievalFilter, RetrievalMode, RetrievalRequest
from ..providers.llm import LLMError
from .context import BudgetExceeded, Scope, is_fatal
from .evidence_pack import EvidencePack, fuse, with_source, within
from .outputs import EvidenceOutput, QueryOutput
from .planner import clean

#: How much text the agent reads to choose from. It is separate from the evidence budget of the writer.
_READING_TOKENS = 6000
_QUERIES_FIRST_ROUND = 3
_QUERIES_LATER = 2
_ENTITIES = 3
KEPT_WITHOUT_A_JUDGEMENT = 5
#: Below this a match is only a similar name, and following it would bring in facts about something else.
_SAME_NAME = 0.6


def search_request(config: ExperimentConfig, query: str, paper_ids: Sequence[PaperId] | None) -> RetrievalRequest:
    """The mode and depth come from the experiment, never from an agent."""
    return RetrievalRequest(
        query=query[:2000],
        mode=RetrievalMode.DENSE if config.factors.retrieval is RetrievalFactor.DENSE else RetrievalMode.HYBRID,
        rerank=config.factors.rerank,
        top_k=config.retrieval.top_k,
        candidates=config.retrieval.candidates,
        filter=RetrievalFilter(paper_ids=list(paper_ids) if paper_ids else None),
    )


def graph_query(config: ExperimentConfig, entities: Sequence[EntityId]) -> GraphQuery:
    """Choose the traversal from the kinds of entity in the question."""
    kinds = {e.split(":", 1)[0] for e in entities}
    if "metric" in kinds:
        kind = GraphQueryKind.RESULTS_FOR_METRIC  # the other entities narrow it, where they can
        entities = [e for e in entities if e.split(":", 1)[0] in RESULT_FILTERS]
    elif len(entities) > 1:
        kind = GraphQueryKind.SHARED_DATASETS if kinds <= {"model", "paper"} else GraphQueryKind.PATHS_BETWEEN
    else:
        kind = GraphQueryKind.MODELS_ON_DATASET if kinds == {"dataset"} else GraphQueryKind.NEIGHBOURS
    hops = config.retrieval.graph_max_hops if kind is GraphQueryKind.PATHS_BETWEEN else 2
    return GraphQuery(
        kind=kind,
        entity_ids=list(entities)[:5],
        max_hops=min(hops, config.retrieval.graph_max_hops),
        limit=config.retrieval.graph_limit,
    )


def restrict_graph(found: QueryGraphOutput, paper_ids: Sequence[PaperId] | None) -> QueryGraphOutput:
    """The graph covers the whole corpus, so a run about chosen papers drops relationships stated by others."""
    if not paper_ids:
        return found
    allowed = set(paper_ids)
    paths = [p for p in found.paths if all(edge.paper_id in allowed for edge in p.edges)]
    cited = {e for p in paths for e in p.evidence_ids}
    return found.model_copy(update={"paths": paths, "evidence": [r for r in found.evidence if r.evidence_id in cited]})


async def explore_graph(
    scope: Scope, names: Sequence[str], paper_ids: Sequence[PaperId] | None
) -> tuple[list[EntityId], list[GraphPath], list[EvidenceRecord]]:
    answers = await asyncio.gather(
        *(scope.try_tool("resolve_entity", ResolveEntityInput(name=name[:200], limit=3)) for name in names)
    )
    best = [a.matches[0] for a in answers if a and a.matches]
    entities = list(dict.fromkeys(m.entity.entity_id for m in best if m.score >= _SAME_NAME))
    if not entities:
        return [], [], []
    found = await scope.try_tool("query_graph", graph_query(scope.config, entities))
    if found is not None and not found.paths and len(entities) > 1:
        # Nothing connects them. What the graph says about the first one can still help.
        found = await scope.try_tool("query_graph", graph_query(scope.config, entities[:1]))
    if found is None:
        return entities, [], []
    found = restrict_graph(found, paper_ids)
    return entities, found.paths, found.evidence


async def _queries_from_dependencies(
    scope: Scope, sub_question: SubQuestion, dependencies: Sequence[EvidenceFindings]
) -> SubQuestion:
    """A second hop: 'which dataset did *that* model use?' can only be searched once the model is known."""
    known = [r for r in chain.from_iterable(zip_longest(*(d.evidence for d in dependencies))) if r is not None]
    if not known:
        return sub_question
    pack = EvidencePack(within(known, _READING_TOKENS // 2))
    try:
        output = await scope.ask(
            "evidence_queries", QueryOutput, gathering=True, sub_question=sub_question.text, evidence=pack.render()
        )
    except LLMError as error:
        if is_fatal(error):
            raise
        await scope.note(error.code, f"queries were not refined: {error}")
        return sub_question
    except BudgetExceeded as limit:
        await scope.note("budget", str(limit))
        return sub_question
    return sub_question.model_copy(
        update={
            "search_queries": clean(output.search_queries, 4) or sub_question.search_queries,
            "entity_names": clean([*output.entity_names, *sub_question.entity_names], 4),
        }
    )


async def _search(
    scope: Scope, searches: Sequence[tuple[str, Sequence[PaperId] | None]]
) -> tuple[list[list[str]], dict[str, Chunk]]:
    outputs = await asyncio.gather(
        *(scope.try_tool("search_passages", search_request(scope.config, q, papers)) for q, papers in searches)
    )
    chunks: dict[str, Chunk] = {}
    rankings = []
    for output in outputs:
        if output is not None:
            chunks |= {r.chunk.chunk_id: r.chunk for r in output.results}
            rankings.append([r.chunk.chunk_id for r in output.results])
    return rankings, chunks


async def gather_evidence(task: Any, scope: Scope) -> dict[str, Any]:
    sub_question: SubQuestion = task["sub_question"]
    previous: EvidenceFindings | None = task.get("previous")
    only: list[PaperId] | None = task.get("paper_ids")
    factors, settings = scope.config.factors, scope.config.retrieval

    if previous is None and task.get("dependencies"):
        sub_question = await _queries_from_dependencies(scope, sub_question, task["dependencies"])

    searches: list[tuple[str, Sequence[PaperId] | None]]
    if previous is None:
        # The papers chosen by the planner are a guess. The sub-question itself is searched without them.
        planned = [q for q in sub_question.search_queries if q.casefold() != sub_question.text.casefold()]
        searches = [(sub_question.text, only), *((q, sub_question.paper_ids or only) for q in planned)]
        searches = searches[:_QUERIES_FIRST_ROUND]
    else:
        searches = [(q, only) for q in (previous.follow_up_queries or [previous.missing or sub_question.text])]
        searches = searches[:_QUERIES_LATER]

    # The graph takes room from the text search, so it is only asked when the planner wants relationships.
    wants_graph = EvidenceNeed.GRAPH in sub_question.needs and bool(sub_question.entity_names)
    use_graph = factors.graph and previous is None and wants_graph
    (rankings, chunks), (entities, paths, graph_records) = await asyncio.gather(
        _search(scope, searches),
        explore_graph(scope, sub_question.entity_names[:_ENTITIES], only) if use_graph else _nothing(),
    )

    # Text search and graph results get equal room.
    seen = set(previous.retrieved.chunk_ids) if previous else set()
    fused = fuse(rankings, settings.rrf_k)
    text_records = [EvidenceRecord.from_chunk(chunks[c]) for c in fused if c not in seen]
    merged = [r for r in chain.from_iterable(zip_longest(text_records, graph_records)) if r is not None]
    known = {r.evidence_id for r in previous.evidence} if previous else set()
    candidates = [r for r in {r.evidence_id: r for r in merged}.values() if r.evidence_id not in known]
    from_graph = [r.locator.chunk_id for r in graph_records if r.locator.chunk_id]
    ranked = fuse([*rankings, from_graph], settings.rrf_k)

    chosen, sufficient, missing, follow_up = await _choose(scope, sub_question, candidates, paths, previous)
    chosen_ids = {r.evidence_id for r in chosen} | known
    evidence = [*(previous.evidence if previous else []), *chosen]
    findings = EvidenceFindings(
        sub_question_id=sub_question.sub_question_id,
        evidence=evidence,
        graph_paths=[
            *(previous.graph_paths if previous else []),
            *(p for p in paths if chosen_ids.intersection(p.evidence_ids)),
        ],
        resolved_entities=entities or (previous.resolved_entities if previous else []),
        visual_candidates=list(
            # Captions are text evidence, but they point at the figure or table they describe.
            dict.fromkeys(e for r in evidence if "-fig-" in (e := r.locator.element_id) or "-tab-" in e)
        ),
        retrieved=RankedIds(
            chunk_ids=list(dict.fromkeys([*(previous.retrieved.chunk_ids if previous else []), *ranked]))
        ),
        rankings=[*(previous.rankings if previous else []), *rankings],
        sufficient=sufficient,
        missing=missing,
        follow_up_queries=follow_up,
    )
    scope.message = f"{len(chosen)} of {len(candidates)} passages kept" + ("" if sufficient else ", more needed")
    return {
        "findings": {sub_question.sub_question_id: findings},
        "evidence": {r.evidence_id: r for r in evidence},
        "graph_paths": [p for p in paths if chosen_ids.intersection(p.evidence_ids)],
    }


async def _nothing() -> tuple[list[EntityId], list[GraphPath], list[EvidenceRecord]]:
    return [], [], []


async def _choose(
    scope: Scope,
    sub_question: SubQuestion,
    candidates: list[EvidenceRecord],
    paths: list[GraphPath],
    previous: EvidenceFindings | None,
) -> tuple[list[EvidenceRecord], bool, str | None, list[str]]:
    kept = list(previous.evidence) if previous else []
    if not candidates:
        return [], False, (previous and previous.missing) or "The search found no passages.", []
    # What was kept earlier is shown again, because 'sufficient' is about everything together.
    earlier = within(kept, _READING_TOKENS // 3)
    pack = EvidencePack([*earlier, *within(candidates, _READING_TOKENS - _READING_TOKENS // 3 * bool(earlier))])
    in_pack = pack.by_id
    pack.paths = with_source(paths, in_pack)[: scope.config.retrieval.graph_limit]
    try:
        output = await scope.ask(
            "evidence", EvidenceOutput, gathering=True, sub_question=sub_question.text, evidence=pack.render()
        )
    except (LLMError, BudgetExceeded) as error:
        if is_fatal(error):
            raise
        await scope.note(
            error.code if isinstance(error, LLMError) else "budget",
            f"the passages were not judged, so the best ranked ones are kept: {error}",
        )
        return candidates[:KEPT_WITHOUT_A_JUDGEMENT], True, None, []
    ids, unknown = pack.resolve(output.relevant)
    if unknown:
        await scope.note("unknown_handle", f"the evidence agent named passages that do not exist: {unknown[:5]}")
    old = {r.evidence_id for r in kept}
    chosen = [in_pack[i] for i in ids if i not in old]
    # Without a single passage nothing can be sufficient, whatever the model says.
    sufficient = output.sufficient and bool(chosen or kept)
    missing = None if sufficient else (output.missing or "The passages do not answer this part.")
    return chosen, sufficient, missing, [] if sufficient else clean(output.follow_up_queries, _QUERIES_LATER)
