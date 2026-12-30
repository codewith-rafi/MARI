"""Authors and citations, taken from the corpus manifest. No model is involved, so these edges need no passage."""

from __future__ import annotations

import unicodedata
from collections.abc import Sequence

from ..contracts.corpus import CorpusPaper
from ..contracts.graph import (
    EdgeStatus,
    EntityType,
    ExtractionMethod,
    GraphEdge,
    GraphEntity,
    RelationType,
)
from .extract import paper_entity


def _author_id(name: str) -> str:
    plain = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return GraphEntity.make_id(EntityType.AUTHOR, plain if plain.strip() else name)


def metadata_graph(papers: Sequence[CorpusPaper], corpus_version: str) -> tuple[list[GraphEntity], list[GraphEdge]]:
    """Authors are told apart by name only, so two people with the same name become one node.

    Citations are kept when both papers are in the corpus.
    """
    present = {paper.paper_id for paper in papers}
    entities = {p.paper_id: paper_entity(p.paper_id, p.title) for p in papers}
    authors: dict[str, GraphEntity] = {}
    edges: dict[str, GraphEdge] = {}

    def connect(type_: RelationType, paper_id: str, target_id: str) -> None:
        source_id = entities[paper_id].entity_id
        edge = GraphEdge(
            edge_id=GraphEdge.make_id(type_, source_id, target_id, paper_id, None),
            type=type_,
            source_id=source_id,
            target_id=target_id,
            paper_id=paper_id,
            method=ExtractionMethod.METADATA,
            extractor=f"corpus-manifest/{corpus_version}",
            status=EdgeStatus.VERIFIED,
            check_note="publisher metadata",
        )
        edges[edge.edge_id] = edge

    for paper in papers:
        for name in paper.authors:
            author_id = _author_id(name)
            known = authors.get(author_id)
            if known is None:
                authors[author_id] = GraphEntity(
                    entity_id=author_id, type=EntityType.AUTHOR, name=name, paper_ids=[paper.paper_id]
                )
            else:
                if paper.paper_id not in known.paper_ids:
                    known.paper_ids = [*known.paper_ids, paper.paper_id]
                if name != known.name and name not in known.aliases:
                    known.aliases = [*known.aliases, name]
            connect(RelationType.AUTHORED_BY, paper.paper_id, author_id)
        for cited in (paper.model_extra or {}).get("cites_in_corpus") or []:
            if cited in present and cited != paper.paper_id:
                connect(RelationType.CITES, paper.paper_id, entities[cited].entity_id)
    return [*entities.values(), *authors.values()], list(edges.values())
