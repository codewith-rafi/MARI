from __future__ import annotations

from mari.contracts.corpus import CorpusPaper
from mari.contracts.graph import EdgeStatus, EntityType, RelationType
from mari.graph.audit import judge, wilson
from mari.graph.consolidate import consolidate, same_entities
from mari.graph.metadata import metadata_graph

from .helpers import edge, entity

M, D = EntityType.MODEL, EntityType.DATASET


def test_spelling_variants_and_unique_aliases_join() -> None:
    a = entity(M, "LLaVA Med X", "PMC1")
    b = entity(M, "LLaVA-MedX", "PMC2", "PMC3")
    long = entity(M, "Knowledge Transformer", "PMC4", aliases=("KTX",))
    short = entity(M, "KTX", "PMC5", "PMC6")
    same = same_entities([a, b, long, short])
    assert same[a.entity_id] == b.entity_id
    assert same[long.entity_id] == short.entity_id


def test_ambiguous_alias_does_not_join() -> None:
    first, second = (
        entity(D, "MIMIC-III", "PMC1", aliases=("MIMIC",)),
        entity(D, "MIMIC-IV", "PMC2", aliases=("MIMIC",)),
    )
    bare = entity(D, "MIMIC", "PMC3")
    assert same_entities([first, second, bare])[bare.entity_id] == bare.entity_id


def test_a_paper_that_uses_both_names_keeps_them_apart() -> None:
    a, b = entity(M, "Knowledge Transformer", "PMC1", aliases=("KTX",)), entity(M, "KTX", "PMC1", "PMC2")
    assert same_entities([a, b])[a.entity_id] == a.entity_id


def test_an_alias_does_not_join_two_versions() -> None:
    second, first = entity(M, "LLaMA-2", "PMC1", aliases=("LLaMA",)), entity(M, "LLaMA", "PMC2", "PMC3")
    assert same_entities([second, first])[second.entity_id] == second.entity_id


def test_one_verified_statement_is_enough_and_comparison_has_no_direction() -> None:
    a, b = entity(M, "Alpha-1", "PMC1"), entity(M, "Beta-2", "PMC1")
    forward = edge(RelationType.COMPARES_WITH, a, b, status=EdgeStatus.REJECTED)
    backward = edge(RelationType.COMPARES_WITH, b, a)
    _, edges = consolidate([a, b], [forward, backward])
    assert [e.status for e in edges] == [EdgeStatus.VERIFIED]
    assert edges[0].evidence_ids == backward.evidence_ids


def test_joined_ends_do_not_leave_a_loop() -> None:
    a, b = entity(M, "Alpha 1", "PMC1"), entity(M, "Alpha-1", "PMC2")
    b = b.model_copy(update={"entity_id": "model:alpha1"})
    _, (only,) = consolidate([a, b], [edge(RelationType.USES_MODEL, a, b)])
    assert (only.status, only.check_note) == (EdgeStatus.REJECTED, "joins_itself")


def test_authors_and_citations_come_from_the_manifest(paper: CorpusPaper) -> None:
    second = CorpusPaper.model_validate(
        paper.model_dump()
        | {"paper_id": "PMC2", "authors": ["Ada Example", "Zoë Ünal"], "cites_in_corpus": ["PMC1", "PMC9"]}
    )
    entities, edges = metadata_graph([paper, second], "1.0")
    by_id = {e.entity_id: e for e in entities}
    assert by_id["author:ada-example"].paper_ids == ["PMC1", "PMC2"]
    assert "author:zoe-unal" in by_id
    assert [(e.source_id, e.target_id) for e in edges if e.type is RelationType.CITES] == [("paper:pmc2", "paper:pmc1")]


def test_audit_counts_only_answers() -> None:
    rows = [{"edge_id": i, "correct": c} for i, c in (("a", "yes"), ("b", "No"), ("c", ""), ("d", "y"))]
    status = {"a": EdgeStatus.VERIFIED, "b": EdgeStatus.VERIFIED, "c": EdgeStatus.VERIFIED, "d": EdgeStatus.REJECTED}
    assert judge(rows, status) == {EdgeStatus.VERIFIED: (1, 2), EdgeStatus.REJECTED: (1, 1)}
    low, high = wilson(90, 100)
    assert (round(low, 3), round(high, 3)) == (0.826, 0.945)
