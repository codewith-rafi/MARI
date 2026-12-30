from __future__ import annotations

from typing import Any

import pytest

from mari.contracts.documents import Chunk, ChunkKind
from mari.contracts.graph import EdgeStatus, RelationType
from mari.graph.extract import LLMGraphExtractor, locate_quote, parse_number, worth_reading
from mari.providers.llm import ChatRequest, LLMError, ScriptedModel

from .helpers import make_chunk

INTRO = "We present RadWriter, a report generator. It extends BLIP-2."
TRAINED = "Our model was trained on MIMIC-CXR. It reached a BLEU-4 of 0.13 on IU X-Ray."
CHUNKS = [
    make_chunk(INTRO, 0, section="Introduction"),
    make_chunk(TRAINED, 1),
    make_chunk("RadWriter was tested on SecretSet.", 2, section="References"),
]
NAMES = {
    "entities": [
        {"name": "RadWriter", "type": "Model", "introduced_here": True, "passage": 1, "quote": INTRO.split(". ")[0]},
        {"name": "MIMIC-CXR", "type": "Dataset", "passage": 2, "quote": "Our model was trained on MIMIC-CXR."},
        {"name": "Imagined-7B", "type": "Model", "passage": 1, "quote": "Imagined-7B is great."},
    ]
}


def scripted(facts: dict[str, Any], names: dict[str, Any] = NAMES) -> ScriptedModel:
    return ScriptedModel(lambda request: names if request.prompt_name.endswith("entities") else facts)


async def extract(facts: dict[str, Any], chunks=CHUNKS):
    model = scripted(facts)
    extractor = LLMGraphExtractor(model, {"PMC1": "RadWriter"})
    entities, edges, evidence = await extractor.extract("PMC1", chunks)
    return entities, edges, {r.evidence_id: r for r in evidence}, extractor.reports["PMC1"], model


def relation(kind: str, source: str, target: str, passage: int, quote: str, **more: Any) -> dict[str, Any]:
    return {"relation": kind, "source": source, "target": target, "passage": passage, "quote": quote, **more}


async def test_evidence_is_copied_from_the_source_and_our_model_is_explained() -> None:
    sloppy = "our model  was trained on MIMIC CXR"
    _, edges, evidence, _, _ = await extract(
        {"relations": [relation("TRAINED_ON", "Our model", "MIMIC-CXR", 2, sloppy)]}
    )
    (edge,) = edges
    assert edge.source_id == "model:radwriter"
    assert edge.status is EdgeStatus.CANDIDATE
    assert [evidence[i].quote for i in edge.evidence_ids] == [
        "Our model was trained on MIMIC-CXR.",
        "We present RadWriter, a report generator.",
    ]


async def test_invented_quote_is_kept_as_rejected() -> None:
    facts = {"relations": [relation("TRAINED_ON", "RadWriter", "MIMIC-CXR", 2, "RadWriter saw all of MIMIC-CXR.")]}
    _, (edge,), _, _, _ = await extract(facts)
    assert (edge.status, edge.check_note) == (EdgeStatus.REJECTED, "quote_not_found")


async def test_metric_keeps_its_conditions() -> None:
    quote = "It reached a BLEU-4 of 0.13 on IU X-Ray."
    facts = {
        "relations": [relation("REPORTS_METRIC", "RadWriter", "BLEU-4", 2, quote, value="0.13", dataset="IU-Xray")]
    }
    _, (edge,), _, _, _ = await extract(facts)
    assert edge.result
    assert (edge.result.value, edge.result.raw_text, edge.result.dataset_id) == (0.13, "0.13", "dataset:iu-x-ray")


async def test_vague_names_and_missing_numbers_are_dropped_and_counted() -> None:
    quote = "It reached a BLEU-4 of 0.13 on IU X-Ray."
    facts = {
        "relations": [
            relation("USES_MODEL", "PAPER", "a transformer", 2, quote),
            relation("USES_MODEL", "PAPER", "transformer", 2, quote),
            relation("REPORTS_METRIC", "RadWriter", "BLEU-4", 2, quote, value="high"),
            relation("COMPARES_WITH", "RadWriter", "our model", 2, quote),
        ]
    }
    _, edges, _, report, _ = await extract(facts)
    assert [e.target_id for e in edges] == [
        "model:a-transformer"
    ]  # odd but harmless: not printed, so verify rejects it
    assert report.dropped == {"name_too_general": 1, "no_number": 1, "joins_itself": 1, "name_not_usable": 1}


async def test_finding_and_its_subject() -> None:
    facts = {
        "findings": [
            {
                "statement": "RadWriter reached a BLEU-4 of 0.13.",
                "about": [{"name": "BLEU-4", "type": "Metric"}, {"name": "RadWriter", "type": "Model"}],
                "passage": 2,
                "quote": "It reached a BLEU-4 of 0.13 on IU X-Ray.",
            }
        ]
    }
    _, edges, _, _, _ = await extract(facts)
    assert [e.type for e in edges] == [RelationType.STATES_FINDING, RelationType.ABOUT, RelationType.ABOUT]


async def test_references_are_not_read_and_names_are_offered() -> None:
    *_, model = await extract({})
    sent = model.requests[-1].user
    assert "SecretSet" not in sent
    assert "- Model: RadWriter (introduced by this paper)" in sent
    assert "Imagined" not in sent


async def test_a_table_is_cited_whole() -> None:
    table = make_chunk("Table 1 Results\nModel BLEU-4\nRadWriter 0.13\nR2Gen 0.10", 1, kind=ChunkKind.TABLE_TEXT)
    facts = {"relations": [relation("REPORTS_METRIC", "RadWriter", "BLEU-4", 2, "RadWriter 0.13", value="0.13")]}
    _, (edge,), evidence, _, _ = await extract(facts, [CHUNKS[0], table])
    assert evidence[edge.evidence_ids[0]].quote == table.text


async def test_long_reply_is_split_and_other_failures_are_reported() -> None:
    def reply(request: ChatRequest) -> dict[str, Any]:
        if request.prompt_name.endswith("entities"):
            return NAMES
        if "[2]" in request.user:
            raise LLMError("truncated", "too long")
        if "trained" in request.user:
            raise LLMError("timeout", "slow")
        return {"relations": [relation("USES_MODEL", "RadWriter", "BLIP-2", 1, "It extends BLIP-2.")]}

    extractor = LLMGraphExtractor(ScriptedModel(reply), {})
    _, edges, _ = await extractor.extract("PMC1", CHUNKS)
    assert len(edges) == 1
    assert extractor.reports["PMC1"].failures == ["PMC1-c0001 to PMC1-c0001: timeout"]


async def test_missing_key_stops_everything() -> None:
    def reply(_: ChatRequest) -> None:
        raise LLMError("no_api_key", "No API key is set.")

    with pytest.raises(LLMError):
        await LLMGraphExtractor(ScriptedModel(reply), {}).extract("PMC1", CHUNKS)


def test_locate_quote_bridges_line_breaks_and_ligatures() -> None:
    text = "The \ufb01ne-\ntuned model (0.81) wins."
    start, end = locate_quote("the fine-tuned model (0.81)", text) or (0, 0)
    assert text[start:end] == "The \ufb01ne-\ntuned model (0.81)"
    assert locate_quote("wins", text) is None


@pytest.mark.parametrize(
    ("text", "value"), [("81.2%", 81.2), ("2,427,475", 2427475), (".81 (.79, .83)", 0.81), ("", None)]
)
def test_parse_number(text: str, value: float | None) -> None:
    assert parse_number(text) == value


async def test_table_facts_bring_the_caption_and_the_header_part() -> None:
    def part(text: str, n: int, kind: ChunkKind) -> Chunk:
        chunk = make_chunk(text, n, kind=kind)
        return chunk.model_copy(update={"spans": [chunk.spans[0].model_copy(update={"element_id": "PMC1-tab-1"})]})

    chunks = [
        CHUNKS[0],
        part("Table 1 Report quality on MIMIC-CXR", 1, ChunkKind.CAPTION),
        part("Model | BLEU-4\nR2Gen | 0.10", 2, ChunkKind.TABLE_TEXT),
        part("RadWriter | 0.13", 3, ChunkKind.TABLE_TEXT),
    ]
    found = relation("REPORTS_METRIC", "RadWriter", "BLEU-4", 4, "RadWriter | 0.13", value="0.13", dataset="MIMIC-CXR")
    _, (edge,), evidence, _, _ = await extract({"relations": [found]}, chunks)
    assert [evidence[i].locator.chunk_id for i in edge.evidence_ids] == ["PMC1-c0003", "PMC1-c0001", "PMC1-c0002"]


def test_what_is_read_for_the_graph() -> None:
    entries = (
        "12. Zhou, Y. et al. A foundation model for retinal images. Nature 622, 156 (2023).\n"
        "[13]. Li D, Zhang L. Feature selection for mammograms. IEEE J. Biomed. 27, 1467 (2023).\n"
    )
    assert not worth_reading(make_chunk(entries, section="Online content"))
    assert not worth_reading(make_chunk(entries, section="Discussion"))
    assert worth_reading(make_chunk(entries + "We trained the model on images from three hospitals in 2023. " * 3))
    assert not worth_reading(make_chunk("Not applicable.", section="Data availability"))
    assert worth_reading(make_chunk("Foundation models need data.", section="7.1 Data availability and quality"))
    assert worth_reading(make_chunk("Extended Data Table 1", section="Additional information", kind=ChunkKind.CAPTION))


async def test_a_reference_entry_is_never_evidence() -> None:
    entry = "12. Xu, S. et al. ELIXR: training RadWriter on MIMIC-CXR reports. Nature 622, 156 (2023)."
    mixed = make_chunk(f"{entry}\nRadWriter was tested on MIMIC-CXR by three readers in our hospital.", 1)
    found = [
        relation("TRAINED_ON", "RadWriter", "MIMIC-CXR", 2, entry),
        relation("EVALUATED_ON", "RadWriter", "MIMIC-CXR", 2, "RadWriter was tested on MIMIC-CXR by three readers"),
    ]
    _, edges, _, _, _ = await extract({"relations": found}, [CHUNKS[0], mixed])
    assert [(e.status, e.check_note) for e in edges] == [
        (EdgeStatus.REJECTED, "quote_from_reference_list"),
        (EdgeStatus.CANDIDATE, None),
    ]
