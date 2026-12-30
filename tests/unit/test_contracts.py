"""The rules that make answers trustworthy are enforced by the types, so they are tested here."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from mari.config import PROJECT_ROOT
from mari.contracts.agents import merge_evidence
from mari.contracts.benchmark import BenchmarkQuestion
from mari.contracts.evidence import EvidenceRecord, VisualInterpretation, VisualReading, quote_is_in
from mari.contracts.experiment import ExperimentConfig, Factors, draft_pairs, load_experiments
from mari.contracts.graph import EdgeStatus, EntityType, GraphEdge, GraphEntity, GraphPath, RelationType
from mari.contracts.labels import normalise_label, parse_label
from mari.contracts.mcp_tools import ToolErrorCode, format_tool_error, parse_tool_error
from mari.contracts.report import (
    AnswerStatus,
    CheckResult,
    Claim,
    ClaimKind,
    ClaimVerdict,
    ReportSection,
    ResearchReport,
    VerdictLabel,
    VerificationCheck,
)


def test_a_quote_from_the_middle_of_a_chunk_points_at_the_page_it_is_printed_on(chunk):
    start = chunk.text.index("It reached")
    record = EvidenceRecord.from_chunk(chunk, start)
    assert record.quote == "It reached an F1 score of 0.81."
    assert record.locator.page == 2
    assert record.locator.element_id == "PMC1-p002-b000"


def test_a_quote_across_a_page_break_keeps_both_regions(chunk):
    assert [r.page for r in EvidenceRecord.from_chunk(chunk).locator.regions] == [1, 2]


def test_evidence_text_cannot_be_changed_after_the_fact(chunk):
    data = EvidenceRecord.from_chunk(chunk).model_dump()
    data["quote"] = data["quote"].replace("0.81", "0.91")
    with pytest.raises(ValidationError, match="does not match its content"):
        EvidenceRecord.model_validate(data)


def test_vlm_output_never_becomes_the_quote(figure):
    interpretation = VisualInterpretation(
        element_id=figure.element_id, model="m", prompt_sha="p", description="Accuracy is 0.93."
    )
    record = EvidenceRecord.from_visual(figure, interpretation)
    assert record.quote == figure.caption
    assert record.evidence_id == EvidenceRecord.from_visual(figure).evidence_id


def test_a_matched_reading_must_say_where_it_was_matched():
    with pytest.raises(ValidationError, match="must name the element"):
        VisualReading(name="F1", value="0.81", check="matched")


def test_parallel_branches_do_not_lose_an_interpretation(figure):
    plain = EvidenceRecord.from_visual(figure)
    read = EvidenceRecord.from_visual(
        figure, VisualInterpretation(element_id=figure.element_id, model="m", prompt_sha="p", description="d")
    )
    key = plain.evidence_id
    assert merge_evidence({key: read}, {key: plain})[key].interpretation is not None
    assert merge_evidence({key: plain}, {key: read})[key].interpretation is not None


@pytest.mark.parametrize(
    ("quote", "source", "expected"),
    [
        ("efficient fine-tuning", "An e\ufb03cient \ufb01ne\u2010\ntuning method", True),
        ("F1 of 0.81", "F1 of 0.91", False),
        ("", "anything", False),
    ],
)
def test_quote_matching_ignores_typography_but_not_content(quote, source, expected):
    assert quote_is_in(quote, source) is expected


def _edge(**changes) -> GraphEdge:
    fields = dict(
        type=RelationType.EVALUATED_ON,
        source_id="model:cxr-llava",
        target_id="dataset:mimic-cxr",
        paper_id="PMC1",
        evidence_ids=["ev-0123456789abcdef"],
        method="llm",
        extractor="test",
        status=EdgeStatus.VERIFIED,
    )
    fields |= changes
    fields["edge_id"] = GraphEdge.make_id(
        fields["type"], fields["source_id"], fields["target_id"], "PMC1", fields.get("result")
    )
    return GraphEdge(**fields)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"evidence_ids": []}, "at least one evidence record"),
        ({"source_id": "dataset:mimic-cxr", "target_id": "model:cxr-llava"}, "cannot join"),
        ({"method": "metadata", "evidence_ids": []}, "must be extracted from text"),
        ({"type": RelationType.REPORTS_METRIC, "target_id": "metric:f1"}, "needs the reported result"),
    ],
)
def test_the_graph_refuses_unsupported_edges(changes, message):
    with pytest.raises(ValidationError, match=message):
        _edge(**changes)


def test_unverified_edges_cannot_reach_an_answer():
    entities = [
        GraphEntity(entity_id="model:cxr-llava", type=EntityType.MODEL, name="CXR-LLaVA"),
        GraphEntity(entity_id="dataset:mimic-cxr", type=EntityType.DATASET, name="MIMIC-CXR"),
    ]
    assert GraphPath(entities=entities, edges=[_edge()]).evidence_ids == ["ev-0123456789abcdef"]
    with pytest.raises(ValidationError, match="only verified edges"):
        GraphPath(entities=entities, edges=[_edge(status=EdgeStatus.CANDIDATE)])


def test_entity_ids_are_stable_across_spellings():
    assert GraphEntity.make_id(EntityType.DATASET, "MIMIC-CXR") == GraphEntity.make_id(EntityType.DATASET, "MIMIC CXR")


def test_a_report_has_no_dangling_claims_or_evidence(chunk):
    record = EvidenceRecord.from_chunk(chunk)
    claim = Claim(claim_id="cl-001", kind=ClaimKind.FACT, text="t", evidence_ids=[record.evidence_id])
    report = dict(question="q", status=AnswerStatus.ANSWERED, claims=[claim])
    ResearchReport(**report, evidence=[record], sections=[ReportSection(heading="h", claim_ids=["cl-001"])])
    with pytest.raises(ValidationError, match="unknown evidence"):
        ResearchReport(**report)
    with pytest.raises(ValidationError, match="unknown claims"):
        ResearchReport(**report, evidence=[record], sections=[ReportSection(heading="h", claim_ids=["cl-002"])])


def test_an_abstention_needs_a_reason():
    with pytest.raises(ValidationError, match="must say why"):
        ResearchReport(question="q", status=AnswerStatus.ABSTAINED)


def test_a_claim_that_failed_a_check_is_not_supported():
    with pytest.raises(ValidationError, match="failed or missing check"):
        ClaimVerdict(
            claim_id="cl-001",
            label=VerdictLabel.SUPPORTED,
            checks=[CheckResult(check=VerificationCheck.NUMBERS_IN_EVIDENCE, passed=False)],
            rationale="r",
        )


def test_every_experiment_changes_exactly_one_factor():
    configs = load_experiments(PROJECT_ROOT / "configs" / "experiments")
    assert list(configs) == ["E0", "E1", "E2", "E3", "E4", "E5", "E6", "S1"]
    changed = {
        c.experiment_id: c.factors.differences(configs[c.compare_with].factors)
        for c in configs.values()
        if c.compare_with
    }
    assert changed == {
        "E1": ["retrieval"],
        "E2": ["retrieval"],
        "E3": ["rerank"],
        "E4": ["graph"],
        "E5": ["multimodal"],
        "E6": ["verification"],
        "S1": ["orchestration"],
    }


def test_a_confounded_experiment_is_refused(tmp_path: Path):
    base = dict(name="n", tests="t")
    first = ExperimentConfig(experiment_id="A", factors=Factors(retrieval="dense"), **base)
    second = ExperimentConfig(
        experiment_id="B", compare_with="A", factors=Factors(retrieval="hybrid", rerank=True), **base
    )
    for config in (first, second):
        (tmp_path / f"{config.experiment_id}.yaml").write_text(config.model_dump_json(), encoding="utf-8")
    with pytest.raises(ValueError, match="must change one factor"):
        load_experiments(tmp_path)


@pytest.mark.parametrize(
    ("printed", "expected"),
    [
        ("Fig. 2 Model performance", "Figure 2"),
        ("FIGURE 10. Overview", "Figure 10"),
        ("Fig. 1 | Study design", "Figure 1"),
        ("Table S1: details", "Table S1"),
        ("TABLE II", "Table II"),
        ("Extended Data Fig. 3 | More", "Extended data Figure 3"),
        ("Supplementary Table 4", "Supplementary Table 4"),
        ("Figures show that", None),
        ("Table salt is", None),
        ("The figure 2 shows", None),
    ],
)
def test_labels(printed, expected):
    assert parse_label(printed) == expected


def test_benchmark_labels_are_normalised_and_drafts_stay_drafts():
    question = dict(
        question_id="q-001",
        split="test",
        type="figure",
        question="?",
        expected_answer="a",
        evidence=[{"paper_id": "PMC1", "page": 2, "label": "Fig. 2"}],
    )
    assert BenchmarkQuestion(**question).evidence[0].label == normalise_label("Figure 2")
    with pytest.raises(ValidationError, match="names the person"):
        BenchmarkQuestion(**question, review="approved")


def test_tool_errors_round_trip():
    text = "Error executing tool x: " + format_tool_error(ToolErrorCode.TIMEOUT, "slow")
    assert parse_tool_error(text) is ToolErrorCode.TIMEOUT
    assert ToolErrorCode.TIMEOUT.retryable and not ToolErrorCode.NOT_FOUND.retryable


def test_exported_schemas_are_up_to_date():
    result = subprocess.run(
        [sys.executable, "scripts/export_contracts.py", "--check"], cwd=PROJECT_ROOT, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_only_the_whole_system_may_be_compared_across_several_parts(tmp_path):
    source = PROJECT_ROOT / "configs" / "experiments"
    for path in source.glob("*.yaml"):
        (tmp_path / path.name).write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
    configs = load_experiments(tmp_path)
    assert configs["E6"].comparisons == ["E5", "E1"]
    assert sum(len(c.comparisons) for c in configs.values()) == 8
    assert draft_pairs(configs.values()) == {"E6": "E5"}
    e4 = (tmp_path / "e4.yaml").read_text(encoding="utf-8")
    (tmp_path / "e4.yaml").write_text(e4.replace("compare_with: E3", "compare_with: E1"), encoding="utf-8")
    with pytest.raises(ValueError, match="must change one factor"):
        load_experiments(tmp_path)
    (tmp_path / "e4.yaml").write_text(e4 + "whole_system_against: E1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="only one condition"):
        load_experiments(tmp_path)
