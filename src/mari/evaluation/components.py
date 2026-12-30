"""Checks of single parts, without the agents. They need no language model, so they cost nothing.

- Search: the question itself is the query, so the ranking does not depend on how an agent rephrased it.
- Graph: is each relationship named in the answer key in the graph?
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ..contracts.benchmark import BenchmarkQuestion, GoldRelation, QuestionType
from ..contracts.experiment import ExperimentConfig, RetrievalFactor
from ..contracts.graph import EntityType, GraphQuery, GraphQueryKind, RelationType
from ..contracts.retrieval import RetrievalMode, RetrievalRequest, VisualSearchRequest
from ..interfaces import GraphStore, PassageRetriever, VisualRetriever
from .matching import Found, matches
from .metrics import METRICS, retrieval_scores
from .stats import mean_interval

SEARCH_METRICS = ("recall_5", "recall_10", "mrr", "ndcg_10", "all_found_10")


async def check_search(
    retriever: PassageRetriever, questions: Sequence[BenchmarkQuestion], configs: Sequence[ExperimentConfig]
) -> dict[str, dict[str, dict[str, float]]]:
    """experiment -> question -> metric, for the distinct search settings among ``configs``."""
    results: dict[str, dict[str, dict[str, float]]] = {}
    seen = set()
    for config in configs:
        f, s = config.factors, config.retrieval
        if f.retrieval is RetrievalFactor.NONE or (f.retrieval, f.rerank) in seen:
            continue
        seen.add((f.retrieval, f.rerank))
        scores = {}
        for question in questions:
            if question.evidence:
                request = RetrievalRequest(
                    query=question.question, mode=RetrievalMode(f.retrieval.value), rerank=f.rerank, top_k=s.top_k,
                    candidates=s.candidates,
                )  # fmt: skip
                hits = await retriever.search(request)
                scores[question.question_id] = retrieval_scores([Found.from_chunk(h.chunk) for h in hits], question)
        results[config.experiment_id] = scores
    return results


async def check_visual_search(
    retriever: VisualRetriever, questions: Sequence[BenchmarkQuestion], top_k: int = 5
) -> dict[str, float]:
    """For figure and table questions: 1 when the right image is among the first ``top_k``."""
    scores = {}
    for question in questions:
        if question.type in (QuestionType.FIGURE, QuestionType.TABLE):
            hits = await retriever.search(VisualSearchRequest(query=question.question, top_k=top_k))
            found = [Found.from_element(hit.element) for hit in hits]
            scores[question.question_id] = float(any(matches(x, g) for x in found for g in question.evidence))
    return scores


OUTCOMES = ("found", "other relation", "not connected", "unknown name")


@dataclass(frozen=True)
class RelationCheck:
    question_id: str
    relation: GoldRelation
    outcome: str  # one of OUTCOMES


async def check_graph(store: GraphStore, questions: Sequence[BenchmarkQuestion]) -> list[RelationCheck]:
    checks = []
    for question in questions:
        for gold in question.relations:
            checks.append(RelationCheck(question.question_id, gold, await _look_up(store, gold)))
    return checks


async def _look_up(store: GraphStore, gold: GoldRelation) -> str:
    # The answer key names papers by id; in the graph their name is the title.
    ends = []
    for name in (gold.source, gold.target):
        if name.startswith("PMC") and name[3:].isdigit():
            ends.append([f"{EntityType.PAPER.value.lower()}:{name.lower()}"])
        else:
            ends.append([match.entity.entity_id for match in await store.resolve(name, None, 3)])
    if not all(ends):
        return "unknown name"
    connected = False
    for source in ends[0]:
        for target in ends[1]:
            if source == target:
                continue
            query = GraphQuery(kind=GraphQueryKind.PATHS_BETWEEN, entity_ids=[source, target], max_hops=1)
            for path in (await store.query(query)).paths:
                connected = True
                if any(edge.type is RelationType(gold.relation) for edge in path.edges):
                    return "found"
    return "other relation" if connected else "not connected"


def render_search(
    found: Mapping[str, Mapping[str, Mapping[str, float]]], images: Mapping[str, float], split: str
) -> str:
    """Tables of means with 95% bootstrap intervals."""
    header = "| Search | n | " + " | ".join(METRICS[m].label for m in SEARCH_METRICS) + " |"
    lines = [f"# Search alone ({split} questions)", "The question is the query. Mean with 95% bootstrap interval.", ""]
    lines += [header, "|" + "---|" * (len(SEARCH_METRICS) + 2)]
    for experiment, scores in found.items():
        cells = [mean_interval([s[m] for s in scores.values()]) for m in SEARCH_METRICS]
        shown = [f"{x.value:.2f} ({x.low:.2f} to {x.high:.2f})" if x else "" for x in cells]
        lines.append(f"| as in {experiment} | {len(scores)} | " + " | ".join(shown) + " |")
    if image := mean_interval(list(images.values())):
        share = f"{100 * image.value:.0f}% ({100 * image.low:.0f}% to {100 * image.high:.0f}%)"
        lines += ["", "Image search: the right figure or table is in the first 5 results for "]
        lines[-1] += f"{share} of {image.n} figure and table questions."
    return "\n".join(lines) + "\n"


def render_graph(checks: Sequence[RelationCheck], split: str) -> str:
    counts = Counter(check.outcome for check in checks)
    lines = [f"# Relationships of the answer key in the graph ({split} questions)", ""]
    lines += ["| Outcome | Relationships |", "|---|---|"]
    lines += [f"| {outcome} | {counts[outcome]} of {len(checks)} |" for outcome in OUTCOMES]
    missing = [check for check in checks if check.outcome != "found"]
    if missing:
        lines += ["", "## Not found", ""]
        lines += [
            f"- {c.question_id}: {c.relation.source} {c.relation.relation} {c.relation.target} ({c.outcome})"
            for c in missing
        ]
    return "\n".join(lines) + "\n"
