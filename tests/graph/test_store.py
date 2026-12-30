"""Traversals against a real Neo4j. Uses the database from docker compose, and refuses to touch one that holds data."""

from __future__ import annotations

from collections.abc import AsyncIterator

import pytest
from neo4j import GraphDatabase
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

from mari.config import get_settings
from mari.contracts.graph import EdgeStatus, EntityType, GraphQuery, GraphQueryKind, RelationType
from mari.db.repository import Repository
from mari.graph.extract import paper_entity
from mari.graph.factory import make_graph_store
from mari.graph.store import GraphUnavailable, Neo4jGraphStore, _similarity, read_neighbourhood

from .helpers import edge, entity, fact

pytestmark = pytest.mark.services
R, T, K = RelationType, EntityType, GraphQueryKind

AUTO_TITLE = "Auto-Rad: generating reports from MRI of the lumbar spine with a generative image-to-text model"
P1, P2 = paper_entity("PMC1", "PlaqueCap paper"), paper_entity("PMC2", AUTO_TITLE)
PLAQUE, AUTO = entity(T.MODEL, "PlaqueCap", "PMC1"), entity(T.MODEL, "Auto-Rad", "PMC2")
GIT = entity(T.MODEL, "GIT", "PMC1", "PMC2", aliases=("GenerativeImage2Text",))
MIMIC, IU = entity(T.DATASET, "MIMIC-CXR", "PMC1", "PMC2"), entity(T.DATASET, "IU X-Ray", "PMC1")
BLEU = entity(T.METRIC, "BLEU-4", "PMC1", "PMC2")
ENTITIES = [P1, P2, PLAQUE, AUTO, GIT, MIMIC, IU, BLEU]
LINKS = [
    (R.USES_MODEL, P1, PLAQUE, "PMC1", {}),
    (R.USES_MODEL, P2, AUTO, "PMC2", {}),
    (R.COMPARES_WITH, PLAQUE, GIT, "PMC1", {}),
    (R.USES_MODEL, AUTO, GIT, "PMC2", {}),
    (R.EVALUATED_ON, PLAQUE, MIMIC, "PMC1", {}),
    (R.EVALUATED_ON, PLAQUE, IU, "PMC1", {}),
    (R.TRAINED_ON, AUTO, MIMIC, "PMC2", {}),
    (R.REPORTS_METRIC, PLAQUE, BLEU, "PMC1", {"value": 0.2, "dataset": MIMIC}),
    (R.REPORTS_METRIC, AUTO, BLEU, "PMC2", {"value": 0.3, "dataset": MIMIC}),
    (R.REPORTS_METRIC, PLAQUE, BLEU, "PMC1", {"value": 0.9, "dataset": IU}),
]
EDGES = [edge(kind, a, b, paper, **more) for kind, a, b, paper, more in LINKS]


@pytest.fixture
async def store() -> AsyncIterator[Neo4jGraphStore]:
    settings = get_settings()
    with GraphDatabase.driver(settings.neo4j_url, auth=("neo4j", settings.neo4j_password.get_secret_value())) as driver:
        found = driver.execute_query("MATCH (m:MariGraph) RETURN m.version AS v").records
        if found and found[0]["v"] != "test":
            pytest.skip("this Neo4j holds a real graph")
        store = make_graph_store(settings, _evidence_store())
        await store.replace(ENTITIES, EDGES, "test")
        yield store
        await store.close()
        driver.execute_query("MATCH (n) WHERE n:MariEntity OR n:MariGraph DETACH DELETE n")


def _evidence_store() -> Repository:
    engine = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
    repository = Repository(engine)
    repository.create_schema()
    repository.save_evidence(fact(a, b, paper) for _, a, b, paper, _ in LINKS)
    return repository


def ask(kind: GraphQueryKind, *entities, **more) -> GraphQuery:
    return GraphQuery(kind=kind, entity_ids=[e.entity_id for e in entities], **more)


def names(output) -> list[list[str]]:
    return [[e.name for e in path.entities] for path in output.paths]


async def test_two_hop_question_across_papers(store) -> None:
    """'PlaqueCap is compared with GIT. Which other paper builds on GIT?'"""
    output = await store.query(ask(K.PATHS_BETWEEN, PLAQUE, P2, max_hops=3))
    assert ["PlaqueCap", "GIT", "Auto-Rad", AUTO_TITLE] in names(output)
    assert {r.evidence_id for r in output.evidence} == {i for p in output.paths for i in p.evidence_ids}
    assert output.graph_version == "test"


async def test_hop_limit_and_relation_filter(store) -> None:
    assert names(await store.query(ask(K.PATHS_BETWEEN, PLAQUE, P2, max_hops=2))) == []
    output = await store.query(ask(K.PATHS_BETWEEN, PLAQUE, AUTO, relations=[R.EVALUATED_ON, R.TRAINED_ON]))
    assert names(output) == [["PlaqueCap", "MIMIC-CXR", "Auto-Rad"]]


async def test_neighbours_keep_room_for_longer_chains(store) -> None:
    output = await store.query(ask(K.NEIGHBOURS, PLAQUE, max_hops=2, limit=6))
    assert {len(path.edges) for path in output.paths} == {1, 2}
    assert len(output.paths) == 6
    assert len({tuple(e.edge_id for e in path.edges) for path in output.paths}) == 6


async def test_models_on_dataset(store) -> None:
    both = names(await store.query(ask(K.MODELS_ON_DATASET, MIMIC)))
    assert sorted(both) == [["Auto-Rad", "MIMIC-CXR"], ["PlaqueCap", "MIMIC-CXR"]]
    tested = await store.query(ask(K.MODELS_ON_DATASET, MIMIC, relations=[R.EVALUATED_ON]))
    assert names(tested) == [["PlaqueCap", "MIMIC-CXR"]]


async def test_results_are_compared_within_a_dataset(store) -> None:
    output = await store.query(ask(K.RESULTS_FOR_METRIC, BLEU))
    assert [(p.edges[0].result.dataset_id, p.edges[0].result.value) for p in output.paths] == [
        ("dataset:iu-x-ray", 0.9),
        ("dataset:mimic-cxr", 0.3),
        ("dataset:mimic-cxr", 0.2),
    ]
    only = await store.query(ask(K.RESULTS_FOR_METRIC, BLEU, MIMIC, PLAQUE))
    assert [p.edges[0].result.value for p in only.paths] == [0.2]


async def test_a_paper_narrows_results_and_models(store) -> None:
    output = await store.query(ask(K.RESULTS_FOR_METRIC, P2, BLEU, limit=1))
    assert [p.edges[0].result.value for p in output.paths] == [0.3]
    assert names(await store.query(ask(K.MODELS_ON_DATASET, MIMIC, P1))) == [["PlaqueCap", "MIMIC-CXR"]]
    author = entity(T.AUTHOR, "Ada Example")
    with pytest.raises(ValueError, match="cannot be narrowed by author"):
        await store.query(ask(K.RESULTS_FOR_METRIC, BLEU, author))


async def test_shared_datasets_for_models_and_papers(store) -> None:
    assert names(await store.query(ask(K.SHARED_DATASETS, PLAQUE, AUTO))) == [["PlaqueCap", "MIMIC-CXR", "Auto-Rad"]]
    assert names(await store.query(ask(K.SHARED_DATASETS, P1, P2))) == [
        ["PlaqueCap paper", "PlaqueCap", "MIMIC-CXR", "Auto-Rad", AUTO_TITLE]
    ]


@pytest.mark.parametrize(
    ("text", "types", "expected"),
    [
        ("mimic cxr dataset", None, MIMIC),
        ("MIMICCXR", None, MIMIC),
        ("GenerativeImage2Text", [T.MODEL], GIT),
        ("PlaqueCapp", None, PLAQUE),
        ('Auto-Rad"~) OR *:*', [T.MODEL], AUTO),
        ("PMC2", [T.PAPER], P2),
        ("Auto-Rad", [T.PAPER], P2),
    ],
)
async def test_resolve(store, text: str, types, expected) -> None:
    matches = await store.resolve(text, types, 3)
    assert matches[0].entity.entity_id == expected.entity_id


async def test_a_missing_name_is_not_replaced_by_a_similar_one(store) -> None:
    llama2 = entity(T.MODEL, "LLaMA-2", "PMC1", aliases=("LLaMA",))
    await store.upsert([entity(T.MODEL, "GPT-4", "PMC1"), llama2, entity(T.METRIC, "AUROC", "PMC1")], [])
    for name in ("GPT-4o", "LLaMA", "MIMIC-CXR-JPG", "BLEU-1"):
        assert all(match.score <= 0.5 for match in await store.resolve(name, None, 5)), name
    (auc,) = await store.resolve("AUC", [T.METRIC], 1)
    assert (auc.entity.name, auc.score) == ("AUROC", 1.0)


def test_a_size_finds_the_model_but_not_another_size():
    model = entity(T.MODEL, "CheXagent")
    assert 0.6 <= _similarity("CheXagent-8B", model) < 1
    assert _similarity("LLaVA-13B", entity(T.MODEL, "LLaVA-7B")) <= 0.5
    assert _similarity("GPT-4o", entity(T.MODEL, "GPT-4")) <= 0.5


async def test_unknown_things_are_empty_not_errors(store) -> None:
    assert await store.resolve("zzzz qqqq", None, 5) == []
    ghost = entity(T.MODEL, "Ghost")
    for kind in (K.NEIGHBOURS, K.PATHS_BETWEEN):
        assert (await store.query(ask(kind, ghost, GIT, max_hops=1, relations=[R.CITES]))).paths == []


async def test_unverified_edges_cannot_enter(store) -> None:
    with pytest.raises(ValueError, match="only verified"):
        await store.upsert([], [edge(R.USES_MODEL, P1, GIT, status=EdgeStatus.CANDIDATE)])
    with pytest.raises(ValueError, match="unknown entities"):
        await store.upsert([], [edge(R.USES_MODEL, P1, entity(T.MODEL, "Ghost"))])


async def test_upsert_joins_aliases(store) -> None:
    await store.upsert([GIT.model_copy(update={"aliases": ["git-base"], "paper_ids": ["PMC3"]})], [])
    (match,) = await store.resolve("git-base", [T.MODEL], 1)
    assert match.entity.aliases == ["GenerativeImage2Text", "git-base"]
    assert match.entity.paper_ids == ["PMC1", "PMC2", "PMC3"]


async def test_view_for_the_interface(store) -> None:
    settings = get_settings()
    with GraphDatabase.driver(settings.neo4j_url, auth=("neo4j", settings.neo4j_password.get_secret_value())) as driver:
        view = read_neighbourhood(driver, GIT.entity_id, 1)
        assert {e.name for e in view.entities} == {"GIT", "PlaqueCap", "Auto-Rad"}
        assert len(view.edges) == 2
        assert read_neighbourhood(driver, "model:nothing", 1).entities == []


async def test_stopped_database_is_reported() -> None:
    settings = get_settings().model_copy(update={"neo4j_url": "bolt://localhost:1"})
    store = make_graph_store(settings, Repository.from_url("sqlite:///:memory:"))
    with pytest.raises(GraphUnavailable):
        await store.query(ask(K.NEIGHBOURS, GIT))
    await store.close()
