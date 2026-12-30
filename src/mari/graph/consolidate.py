"""Joining the graphs of single papers into one."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence

from ..contracts.graph import EdgeStatus, EntityType, GraphEdge, GraphEntity, RelationType
from .names import is_other_version, name_key

_SHARED = (EntityType.MODEL, EntityType.DATASET, EntityType.TASK, EntityType.METRIC)
_RANK = {EdgeStatus.VERIFIED: 0, EdgeStatus.CANDIDATE: 1, EdgeStatus.REJECTED: 2}
_MAX_EVIDENCE = 4


def _find(parent: dict[str, str], item: str) -> str:
    while parent[item] != item:
        parent[item] = parent[parent[item]]
        item = parent[item]
    return item


def same_entities(entities: Sequence[GraphEntity]) -> dict[str, str]:
    """Map each entity id to the id that represents it.

    Two nodes join when their names have the same key ('LLaVA Med', 'LLaVA-Med'), or when one is the only node that
    lists the other's name as an alias. They stay apart when some paper uses both as different things, and when the
    names look like versions of one thing: a paper may say 'LLaMA' for its LLaMA-2, but others mean the first LLaMA.
    """
    parent = {entity.entity_id: entity.entity_id for entity in entities}
    papers: dict[str, set[str]] = defaultdict(set)
    named: dict[tuple[EntityType, str], set[str]] = defaultdict(set)
    claimed: dict[tuple[EntityType, str], set[str]] = defaultdict(set)
    for entity in entities:
        if entity.type not in _SHARED:
            continue
        papers[entity.entity_id].update(entity.paper_ids)
        key = name_key(entity.type, entity.name)
        named[entity.type, key].add(entity.entity_id)
        for alias in entity.aliases:
            alias_key = name_key(entity.type, alias)
            if alias_key != key and not is_other_version(entity.type, entity.name, alias):
                claimed[entity.type, alias_key].add(entity.entity_id)
    for ids in named.values():
        first, *others = sorted(ids)
        for other in others:
            parent[_find(parent, other)] = _find(parent, first)
    for key, claimants in sorted(claimed.items()):
        roots = {_find(parent, i) for i in claimants}
        owners = {_find(parent, i) for i in named.get(key, ())} - roots
        if len(roots) != 1 or len(owners) != 1:
            continue
        root, owner = roots.pop(), owners.pop()
        members = {side: [i for i in papers if _find(parent, i) == side] for side in (root, owner)}
        used_together = set().union(*(papers[i] for i in members[root])) & set().union(
            *(papers[i] for i in members[owner])
        )
        if not used_together:
            parent[owner] = root

    support = {i: (-len(papers[i]), len(i), i) for i in parent}
    groups: dict[str, list[str]] = defaultdict(list)
    for entity_id in parent:
        groups[_find(parent, entity_id)].append(entity_id)
    return {member: min(group, key=lambda i: support[i]) for group in groups.values() for member in group}


def merge_entities(entities: Iterable[GraphEntity], same: dict[str, str]) -> list[GraphEntity]:
    groups: dict[str, list[GraphEntity]] = defaultdict(list)
    for entity in entities:
        groups[same.get(entity.entity_id, entity.entity_id)].append(entity)
    merged = []
    for entity_id, group in groups.items():
        counts = Counter(e.name for e in group if e.entity_id == entity_id)
        name = min(counts, key=lambda n: (-counts[n], n))
        spellings = {s for e in group for s in (e.name, *e.aliases)} - {name}
        merged.append(
            GraphEntity(
                entity_id=entity_id,
                type=group[0].type,
                name=name,
                aliases=sorted(spellings),
                paper_ids=sorted({p for e in group for p in e.paper_ids}),
            )
        )
    return sorted(merged, key=lambda e: e.entity_id)


def merge_edges(edges: Iterable[GraphEdge], same: dict[str, str]) -> list[GraphEdge]:
    """Rewrite edges to the joined entities. One verified statement of an edge is enough to verify it."""
    groups: dict[str, list[GraphEdge]] = defaultdict(list)
    for edge in edges:
        source, target = same.get(edge.source_id, edge.source_id), same.get(edge.target_id, edge.target_id)
        if edge.type is RelationType.COMPARES_WITH:
            source, target = sorted((source, target))
        result = edge.result
        if result:
            result = result.model_copy(
                update={
                    "dataset_id": same.get(result.dataset_id or "", result.dataset_id),
                    "task_id": same.get(result.task_id or "", result.task_id),
                }
            )
        changes = {
            "edge_id": GraphEdge.make_id(edge.type, source, target, edge.paper_id, result),
            "source_id": source,
            "target_id": target,
            "result": result,
        }
        if source == target:
            changes |= {"status": EdgeStatus.REJECTED, "check_note": "joins_itself"}
        rewritten = edge.model_copy(update=changes)
        groups[rewritten.edge_id].append(rewritten)
    merged = []
    for group in groups.values():
        best = min(group, key=lambda e: _RANK[e.status])
        evidence = dict.fromkeys(i for e in group if e.status is best.status for i in e.evidence_ids)
        merged.append(best.model_copy(update={"evidence_ids": list(evidence)[:_MAX_EVIDENCE]}))
    return sorted(merged, key=lambda e: e.edge_id)


def consolidate(
    entities: Sequence[GraphEntity], edges: Sequence[GraphEdge]
) -> tuple[list[GraphEntity], list[GraphEdge]]:
    same = same_entities(entities)
    return merge_entities(entities, same), merge_edges(edges, same)
