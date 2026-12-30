"""Knowledge graph: a closed schema in which every edge carries its evidence."""

from __future__ import annotations

from enum import StrEnum
from typing import Self

from pydantic import Field, model_validator

from .base import Contract, EdgeId, EntityId, EvidenceId, PaperId, Score01, short_hash, slugify


class EntityType(StrEnum):
    PAPER = "Paper"
    AUTHOR = "Author"
    MODEL = "Model"
    DATASET = "Dataset"
    TASK = "Task"
    METRIC = "Metric"
    FINDING = "Finding"


class RelationType(StrEnum):
    AUTHORED_BY = "AUTHORED_BY"
    USES_MODEL = "USES_MODEL"
    TRAINED_ON = "TRAINED_ON"
    EVALUATED_ON = "EVALUATED_ON"
    REPORTS_METRIC = "REPORTS_METRIC"
    ADDRESSES_TASK = "ADDRESSES_TASK"
    CITES = "CITES"
    COMPARES_WITH = "COMPARES_WITH"
    # Added to the original eight, because without them Finding nodes would be unreachable.
    STATES_FINDING = "STATES_FINDING"
    ABOUT = "ABOUT"


_E = EntityType
_R = RelationType
#: The only (source, target) types each relationship may join.
ALLOWED_ENDPOINTS: dict[RelationType, frozenset[tuple[EntityType, EntityType]]] = {
    _R.AUTHORED_BY: frozenset({(_E.PAPER, _E.AUTHOR)}),
    _R.USES_MODEL: frozenset({(_E.PAPER, _E.MODEL), (_E.MODEL, _E.MODEL)}),
    _R.TRAINED_ON: frozenset({(_E.MODEL, _E.DATASET)}),
    _R.EVALUATED_ON: frozenset({(_E.MODEL, _E.DATASET)}),
    _R.REPORTS_METRIC: frozenset({(_E.MODEL, _E.METRIC)}),
    _R.ADDRESSES_TASK: frozenset({(_E.PAPER, _E.TASK), (_E.MODEL, _E.TASK)}),
    _R.CITES: frozenset({(_E.PAPER, _E.PAPER)}),
    _R.COMPARES_WITH: frozenset({(_E.MODEL, _E.MODEL)}),
    _R.STATES_FINDING: frozenset({(_E.PAPER, _E.FINDING)}),
    _R.ABOUT: frozenset({(_E.FINDING, t) for t in (_E.MODEL, _E.DATASET, _E.TASK, _E.METRIC)}),
}
#: Relationships copied from publisher metadata. They need no passage, and they are not produced by an LLM.
METADATA_RELATIONS = frozenset({_R.AUTHORED_BY, _R.CITES})


class GraphEntity(Contract):
    entity_id: EntityId
    type: EntityType
    name: str = Field(min_length=1)
    aliases: list[str] = []
    paper_ids: list[PaperId] = []

    @staticmethod
    def make_id(type_: EntityType, name: str) -> str:
        slug = slugify(name)[:120].strip("-.")
        return f"{type_.value.lower()}:{slug or short_hash(name)}"

    @model_validator(mode="after")
    def _prefix_matches(self) -> Self:
        if self.entity_id.split(":", 1)[0] != self.type.value.lower():
            raise ValueError("entity_id prefix must match the entity type")
        return self


class EdgeStatus(StrEnum):
    CANDIDATE = "candidate"  # extracted, not checked: must never reach a query result
    VERIFIED = "verified"
    REJECTED = "rejected"  # kept so that extraction precision can be measured


class ExtractionMethod(StrEnum):
    METADATA = "metadata"
    LLM = "llm"


class MetricResult(Contract):
    """A reported number and the conditions under which it holds. Numbers without these are not comparable."""

    value: float
    raw_text: str = Field(description="The value exactly as printed, e.g. '0.81 (0.79, 0.83)'.")
    unit: str | None = None
    dataset_id: EntityId | None = None
    task_id: EntityId | None = None
    split: str | None = None


class GraphEdge(Contract):
    """One relationship as stated by one paper. Two papers stating the same thing give two edges."""

    edge_id: EdgeId
    type: RelationType
    source_id: EntityId
    target_id: EntityId
    paper_id: PaperId
    evidence_ids: list[EvidenceId] = []
    result: MetricResult | None = None
    method: ExtractionMethod
    extractor: str = Field(description="Model or script that produced the edge, with its version.")
    status: EdgeStatus = EdgeStatus.CANDIDATE
    check_note: str | None = None
    confidence: Score01 | None = None

    @staticmethod
    def make_id(type_: RelationType, source_id: str, target_id: str, paper_id: str, result: MetricResult | None) -> str:
        qualifiers = result.model_dump(mode="json") if result else None
        return f"ed-{short_hash(type_.value, source_id, target_id, paper_id, qualifiers)}"

    @model_validator(mode="after")
    def _valid(self) -> Self:
        by_prefix = {t.value.lower(): t for t in EntityType}
        ends = (by_prefix[self.source_id.split(":")[0]], by_prefix[self.target_id.split(":")[0]])
        if ends not in ALLOWED_ENDPOINTS[self.type]:
            raise ValueError(f"{self.type} cannot join {ends[0]} to {ends[1]}")
        if self.method is ExtractionMethod.METADATA:
            if self.type not in METADATA_RELATIONS:
                raise ValueError(f"{self.type} must be extracted from text, with evidence")
        elif not self.evidence_ids:
            raise ValueError("an extracted edge needs at least one evidence record")
        if self.type is RelationType.REPORTS_METRIC and self.result is None:
            raise ValueError("REPORTS_METRIC needs the reported result")
        return self


class GraphPath(Contract):
    """A connected chain returned by a graph query. ``edges[i]`` joins ``entities[i]`` and ``entities[i + 1]``."""

    entities: list[GraphEntity] = Field(min_length=1)
    edges: list[GraphEdge] = []

    @model_validator(mode="after")
    def _connected(self) -> Self:
        if len(self.edges) != len(self.entities) - 1:
            raise ValueError("a path needs exactly one edge between neighbouring entities")
        for left, edge, right in zip(self.entities, self.edges, self.entities[1:], strict=False):
            if {edge.source_id, edge.target_id} != {left.entity_id, right.entity_id}:
                raise ValueError(f"{edge.edge_id} does not join its neighbours")
            if edge.status is not EdgeStatus.VERIFIED:
                raise ValueError("only verified edges may appear in results")
        return self

    @property
    def evidence_ids(self) -> list[str]:
        return list(dict.fromkeys(e for edge in self.edges for e in edge.evidence_ids))


class GraphQueryKind(StrEnum):
    """The supported traversals. There is no free-form Cypher, so a prompt cannot reach the database."""

    NEIGHBOURS = "neighbours"
    PATHS_BETWEEN = "paths_between"
    MODELS_ON_DATASET = "models_on_dataset"
    RESULTS_FOR_METRIC = "results_for_metric"
    SHARED_DATASETS = "shared_datasets"


#: Kinds of entity that can narrow the question which results were reported for a metric.
RESULT_FILTERS = frozenset({"metric", "paper", "model", "dataset", "task"})


class GraphQuery(Contract):
    kind: GraphQueryKind
    entity_ids: list[EntityId] = Field(min_length=1, max_length=5)
    relations: list[RelationType] | None = None
    max_hops: int = Field(default=2, ge=1, le=4)
    limit: int = Field(default=20, ge=1, le=100)

    @model_validator(mode="after")
    def _enough_entities(self) -> Self:
        if self.kind in (GraphQueryKind.PATHS_BETWEEN, GraphQueryKind.SHARED_DATASETS) and len(self.entity_ids) < 2:
            raise ValueError(f"{self.kind} needs at least two entities")
        return self
