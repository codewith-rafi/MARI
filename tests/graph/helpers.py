from __future__ import annotations

from mari.contracts.base import BBox
from mari.contracts.documents import Chunk, ChunkKind, ChunkSpan, PageRegion
from mari.contracts.evidence import EvidenceRecord
from mari.contracts.graph import (
    EdgeStatus,
    EntityType,
    ExtractionMethod,
    GraphEdge,
    GraphEntity,
    MetricResult,
    RelationType,
)
from mari.graph.names import entity_id, preferred_name

REGION = PageRegion(page=3, bbox=BBox(x0=0.1, y0=0.1, x1=0.9, y1=0.2))


def make_chunk(
    text: str, n: int = 0, paper: str = "PMC1", section: str = "Results", kind: ChunkKind = ChunkKind.TEXT
) -> Chunk:
    element = f"{paper}-tab-{n}" if kind is ChunkKind.TABLE_TEXT else f"{paper}-p003-b{n:03}"
    return Chunk(
        chunk_id=f"{paper}-c{n:04}",
        paper_id=paper,
        kind=kind,
        order=n,
        text=text,
        section_path=[section],
        token_count=max(1, len(text) // 4),
        spans=[ChunkSpan(start=0, end=len(text), element_id=element, region=REGION)],
    )


def entity(type_: EntityType, name: str, *papers: str, aliases: tuple[str, ...] = ()) -> GraphEntity:
    preferred = preferred_name(type_, name)
    return GraphEntity(
        entity_id=entity_id(type_, preferred), type=type_, name=preferred, aliases=[*aliases], paper_ids=[*papers]
    )


def edge(
    type_: RelationType,
    source: GraphEntity,
    target: GraphEntity,
    paper: str = "PMC1",
    evidence: EvidenceRecord | None = None,
    value: float | None = None,
    dataset: GraphEntity | None = None,
    status: EdgeStatus = EdgeStatus.VERIFIED,
) -> GraphEdge:
    result = None
    if value is not None:
        result = MetricResult(value=value, raw_text=str(value), dataset_id=dataset.entity_id if dataset else None)
    evidence = evidence or fact(source, target, paper)
    return GraphEdge(
        edge_id=GraphEdge.make_id(type_, source.entity_id, target.entity_id, paper, result),
        type=type_,
        source_id=source.entity_id,
        target_id=target.entity_id,
        paper_id=paper,
        evidence_ids=[evidence.evidence_id],
        result=result,
        method=ExtractionMethod.LLM,
        extractor="test",
        status=status,
    )


def fact(source: GraphEntity, target: GraphEntity, paper: str) -> EvidenceRecord:
    return EvidenceRecord.from_chunk(make_chunk(f"{source.name} and {target.name}.", paper=paper))
