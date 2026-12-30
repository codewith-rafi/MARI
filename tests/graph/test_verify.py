from __future__ import annotations

from typing import Any

import pytest

from mari.contracts.documents import ChunkKind, DocumentElement, ElementKind, TableCell, TableData
from mari.contracts.evidence import EvidenceRecord
from mari.contracts.graph import EdgeStatus, EntityType, GraphEdge, GraphEntity, RelationType
from mari.graph.extract import paper_entity
from mari.graph.verify import EdgeVerifier
from mari.providers.llm import ChatRequest, ScriptedModel

from .helpers import REGION, edge, entity, make_chunk

RAD = entity(EntityType.MODEL, "RadWriter", "PMC1")
R2 = entity(EntityType.MODEL, "R2Gen", "PMC1")
MIMIC = entity(EntityType.DATASET, "MIMIC-CXR", "PMC1")
BLEU = entity(EntityType.METRIC, "BLEU-4", "PMC1")
PRO = entity(EntityType.MODEL, "RadWriter-Pro", "PMC1")
ENTITIES = [RAD, PRO, R2, MIMIC, BLEU, paper_entity("PMC1", "A paper")]


def candidate(
    type_: RelationType, a: GraphEntity, b: GraphEntity, text: str, **more: Any
) -> tuple[GraphEdge, EvidenceRecord]:
    record = EvidenceRecord.from_chunk(make_chunk(text))
    return edge(type_, a, b, evidence=record, status=EdgeStatus.CANDIDATE, **more), record


def all_supported(request: ChatRequest) -> dict[str, Any]:
    n = request.user.count("[evidence: ")
    return {"verdicts": [{"number": i + 1, "verdict": "supported", "reason": "stated"} for i in range(n)]}


async def verify(pairs, reply=all_supported, element=lambda _: None, entities=ENTITIES):
    model = ScriptedModel(reply)
    edges = await EdgeVerifier(model, element).verify(entities, [p[0] for p in pairs], [p[1] for p in pairs])
    return {e.edge_id: e for e in edges}, model


async def test_supported_edge_is_verified() -> None:
    pair = candidate(RelationType.TRAINED_ON, RAD, MIMIC, "RadWriter was trained on MIMIC-CXR.")
    edges, model = await verify([pair])
    assert edges[pair[0].edge_id].status is EdgeStatus.VERIFIED
    assert (
        "The model RadWriter was trained, pre-trained or fine-tuned on the dataset MIMIC-CXR." in model.requests[0].user
    )


@pytest.mark.parametrize(
    ("pair", "note"),
    [
        (
            candidate(RelationType.TRAINED_ON, RAD, MIMIC, "RadWriter was trained on private data."),
            "name_not_in_evidence",
        ),
        (candidate(RelationType.REPORTS_METRIC, RAD, BLEU, "RadWriter: BLEU-4 0.131", value=0.13), "number_not_in"),
        (
            candidate(RelationType.REPORTS_METRIC, RAD, BLEU, "RadWriter: BLEU-4 0.13", value=0.13, dataset=MIMIC),
            "name_not_in_evidence: MIMIC-CXR",
        ),
        (candidate(RelationType.REPORTS_METRIC, RAD, BLEU, "RadWriter: BLEU-4 -0.13", value=0.13), "number_not_in"),
        (candidate(RelationType.REPORTS_METRIC, RAD, BLEU, "RadWriter: BLEU-4 0.13", value=-0.13), "number_not_in"),
        (candidate(RelationType.TRAINED_ON, RAD, MIMIC, "RadWriter-Pro was trained on MIMIC-CXR."), "name_not_in"),
    ],
)
async def test_text_checks_reject_without_asking_the_model(pair, note: str) -> None:
    edges, model = await verify([pair])
    result = edges[pair[0].edge_id]
    assert result.status is EdgeStatus.REJECTED
    assert (result.check_note or "").startswith(note)
    assert model.requests == []


@pytest.mark.parametrize(
    "text", ["RadWriter: BLEU-4 0.09-0.13", "RadWriter: BLEU-4 0.09 -0.13", "RadWriter BLEU-4: .13"]
)
async def test_a_range_dash_is_not_a_minus(text: str) -> None:
    pair = candidate(RelationType.REPORTS_METRIC, RAD, BLEU, text, value=0.13)
    edges, _ = await verify([pair])
    assert edges[pair[0].edge_id].status is EdgeStatus.VERIFIED


@pytest.mark.parametrize(
    ("verdicts", "note"),
    [
        ([{"number": 1, "verdict": "not_supported", "reason": "only cited"}], "not_supported: only cited"),
        ([], "no_verdict"),
        (
            [{"number": 1, "verdict": "supported"}, {"number": 1, "verdict": "not_supported", "reason": "no"}],
            "not_supported: no",
        ),
    ],
)
async def test_model_can_only_reject(verdicts, note: str) -> None:
    pair = candidate(RelationType.TRAINED_ON, RAD, MIMIC, "RadWriter was trained on MIMIC-CXR.")
    edges, _ = await verify([pair], lambda _: {"verdicts": verdicts})
    assert (edges[pair[0].edge_id].status, edges[pair[0].edge_id].check_note) == (EdgeStatus.REJECTED, note)


async def test_rejected_finding_takes_its_subject_with_it() -> None:
    text = "RadWriter fails on rare diseases."
    finding = GraphEntity(entity_id="finding:pmc1-a", type=EntityType.FINDING, name=text, paper_ids=["PMC1"])
    states = candidate(RelationType.STATES_FINDING, ENTITIES[-1], finding, text)
    about = candidate(RelationType.ABOUT, finding, RAD, text)
    entities = [*ENTITIES, finding]
    edges, _ = await verify([states, about], entities=entities)
    assert {e.status for e in edges.values()} == {EdgeStatus.VERIFIED}
    edges, _ = await verify([states, about], lambda _: {"verdicts": []}, entities=entities)
    assert edges[about[0].edge_id].check_note == "finding_rejected"


GRID = [
    ["Model", "BLEU-4", "ROUGE-L"],
    ["R2Gen", "0.10", "0.27"],
    ["RadWriter", "0.13", "0.30"],
    ["Ours", "0.15", "0.33"],
]
TABLE = TableData(
    n_rows=4,
    n_cols=3,
    cells=[TableCell(row=r, col=c, text=t) for r, line in enumerate(GRID) for c, t in enumerate(line)],
)


async def test_neighbouring_row_is_rejected_through_the_verifier() -> None:
    chunk = make_chunk("\n".join(" ".join(line) for line in GRID), kind=ChunkKind.TABLE_TEXT)
    record = EvidenceRecord.from_chunk(chunk)
    element = DocumentElement(
        element_id=chunk.spans[0].element_id,
        paper_id="PMC1",
        kind=ElementKind.TABLE,
        order=0,
        region=REGION,
        text=chunk.text,
        table=TABLE,
    )
    right, wrong = (
        edge(RelationType.REPORTS_METRIC, RAD, BLEU, evidence=record, value=v, status=EdgeStatus.CANDIDATE)
        for v in (0.13, 0.1)
    )
    edges, _ = await verify([(right, record), (wrong, record)], element=lambda _: element)
    assert edges[right.edge_id].status is EdgeStatus.VERIFIED
    assert (edges[wrong.edge_id].check_note or "").startswith("number_not_in_line_with_names")
