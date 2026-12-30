"""Problems found by the cross-check of 2026-12-26. The numbers are those of its lists: B1 to D4 for the code check,
x3 to x14 for the experiment check."""

from __future__ import annotations

import re

import pytest
from fakes import FakeReader, Script, handle_of, make_backends, make_paper, shown_handles
from langgraph.checkpoint.memory import InMemorySaver

from mari.agents.checks import check_numbers, missing_numbers, rests_on_a_reading
from mari.agents.evidence import graph_query
from mari.agents.evidence_pack import EvidencePack, build_pack, cost_of
from mari.agents.service import QuestionRunner, RunFailed
from mari.agents.system import AgentSystem, manifest_builder
from mari.config import PROJECT_ROOT, Settings
from mari.contracts.agents import ClaimEdit, EvidenceFindings, HumanReview, MultimodalFindings
from mari.contracts.documents import ElementKind
from mari.contracts.evidence import EvidenceRecord, ReadingCheck, VisualInterpretation, VisualReading
from mari.contracts.experiment import load_experiments
from mari.contracts.mcp_tools import ToolErrorCode
from mari.contracts.report import Claim
from mari.mcp_server.server import create_server, tool_error
from mari.providers.llm import LLMError
from mari.runtime import checkpoint_serializer

CONFIGS = load_experiments(PROJECT_ROOT / "configs" / "experiments")
QUESTION = "Which F1 score did AlphaCXR reach on CheXpert?"
TRUE = "AlphaCXR reached an F1 score of 0.81 on CheXpert."


@pytest.fixture
def backends(tmp_path):
    return make_backends(tmp_path)


def system(model, backends, reader=None, before=None) -> AgentSystem:
    return AgentSystem(
        llm=model,
        tools=create_server(backends, before),
        visuals=reader or FakeReader(),
        checkpointer=InMemorySaver(serde=checkpoint_serializer()),
    )


def runner(model, backends, reader=None, before=None) -> QuestionRunner:
    settings = Settings(_env_file=None)
    return QuestionRunner(system(model, backends, reader, before), manifest_builder(settings, backends.repository))


def config(name: str, **budget):
    base = CONFIGS[name]
    return base.model_copy(update={"budget": base.budget.model_copy(update=budget)})


def sub(text: str, *needs: str, **more):
    return {"text": text, "needs": list(needs) or ["text"], "search_queries": [text], **more}


def claim(number: int, text: str, *evidence: str, kind: str = "fact"):
    return {"number": number, "kind": kind, "text": text, "evidence": list(evidence)}


def prompt(model: Script, name: str) -> str:
    return next(r.user for r in model.requests if r.prompt_name == name)


# --- B: checks that confirmed wrong values ---------------------------------------------------------------------------


def many_claims(count: int):
    return lambda r: {
        "claims": [claim(n, f"{TRUE[:-1]}, view {'I' * n}.", handle_of(r, "0.81")) for n in range(1, count + 1)]
    }


async def test_b1_a_batch_that_counts_from_one_cannot_overwrite_another(backends):
    def judge(request):
        numbers = [int(n) for n in re.findall(r"^(\d+)\. \(", request.user, re.MULTILINE)]
        label = "unsupported" if numbers[0] == 1 else "supported"
        return {"verdicts": [{"number": n, "label": label, "rationale": "r"} for n in range(1, len(numbers) + 1)]}

    model = Script(synthesis=many_claims(12), verification=judge, revision={"changes": []})
    outcome = await system(model, backends).start(QUESTION, CONFIGS["E6"], "r1")
    labels = [v.label.value for v in outcome.verification.verdicts]
    assert labels == ["unsupported"] * 10 + ["partial"] * 2
    assert "wrong_numbers" in {e.code for e in outcome.errors}


async def test_b1_a_claim_with_two_different_verdicts_is_not_judged(backends):
    both = [{"number": 1, "label": label, "rationale": "r"} for label in ("supported", "unsupported")]
    outcome = await system(Script(verification={"verdicts": both}), backends).start(QUESTION, CONFIGS["E6"], "r1")
    verdict = outcome.report.verdicts[0]
    assert verdict.label == "partial" and verdict.checks[-1].passed is None


@pytest.mark.parametrize(
    ("text", "source"),
    [
        ("The AUROC changed by 0.12.", "the AUROC changed by -0.12"),
        ("The model changed AUROC by -0.12.", "AUROC improved by 0.12"),
        ("It was trained on 300k images.", "It was trained on 30k images."),
        ("It has 70B parameters.", "It has 7B parameters."),
        ("Training took 12h.", "Training took 48h."),
        ("It is 3.2x faster.", "It is 1.1x faster."),
        ("It used 1.5 billion images.", "It used 1.5 million images."),
        ("The error was 0.5%.", "The F1 was 0.5."),
        ("Accuracy was 81%.", "We enrolled 81 patients."),
        ("We enrolled 81 patients.", "The accuracy was 81%."),
        ("It was tested on seven datasets.", "It was tested on three datasets."),
        ("It used one hundred scans.", "It used 40 scans."),
        ("It has 105 images.", "It has 10⁵ images."),
    ],
)
def test_b2_a_different_value_is_noticed(text, source):
    assert missing_numbers(text, source)


@pytest.mark.parametrize(
    ("text", "source"),
    [
        ("It used 227827 studies.", "It used 227 827 studies."),
        ("It used 227,827 studies.", "It used 227\u2009827 studies."),
        ("The AUROC was 0.81.", "AUROC 0.81a"),
        ("The AUROC was 0.81.", "AUROC 0.81²"),
        ("It has 100,000 images.", "It has 10⁵ images."),
        ("It used 1.5 million images.", "It used 1.5M images."),
        ("It used 30,000 images.", "It used 30k images."),
        ("LLaVA 7B is small.", "LLaVA-7B is small."),
        ("The AUROC fell by 0.12.", "a change of −0.12"),
        ("The accuracy is 81.2%.", "Accuracy (%) | AlphaCXR | 81.2"),
        ("It lies between 81.2 and 79.3%.", "81.2% and 79.3%"),
        ("The two models use zero-shot prompts.", "Both are prompted."),
        ("It was read by twelve experts.", "read by 12 experts"),
    ],
)
def test_b2_the_same_value_in_another_spelling_is_accepted(text, source):
    assert missing_numbers(text, source) == []


def _figure(*readings: tuple[str, str, ReadingCheck], text: str = "Bars.") -> EvidenceRecord:
    element = make_paper("PMC1")[1].element("PMC1-fig-1")
    interpretation = VisualInterpretation(
        element_id=element.element_id,
        model="m",
        prompt_sha="s",
        description=text,
        readings=[
            VisualReading(
                name=name,
                value=value,
                check=check,
                matched_element_id=element.element_id if check is ReadingCheck.MATCHED else None,
            )
            for name, value, check in readings
        ],
    )
    return EvidenceRecord.from_visual(element, interpretation)


def test_b6_the_reading_of_one_model_does_not_support_another():
    figure = _figure(
        ("AlphaCXR, accuracy", "0.85", ReadingCheck.UNCHECKED),
        ("BetaCXR, accuracy", "0.83", ReadingCheck.UNCHECKED),
        text="AlphaCXR has 0.85 and BetaCXR 0.83.",
    )
    assert check_numbers("BetaCXR has an accuracy of about 0.83.", [figure]).passed
    wrong = check_numbers("BetaCXR has an accuracy of about 0.85.", [figure])
    assert not wrong.passed and "something else" in wrong.detail
    alone = _figure(("AlphaCXR, accuracy", "0.85", ReadingCheck.MATCHED))
    assert not check_numbers("BetaCXR has an accuracy of 0.85.", [alone]).passed


def test_b3_printed_in_a_figure_is_not_a_confirmed_value():
    figure = _figure(("AlphaCXR, accuracy", "0.85", ReadingCheck.PRINTED))
    result = check_numbers("AlphaCXR has an accuracy of 0.85.", [figure])
    assert result.passed and "not confirmed" in result.detail


def test_b6_a_mismatch_survives_when_readings_are_merged():
    records = [_figure(("AUC", "0.7", check)) for check in (ReadingCheck.MISMATCHED, ReadingCheck.MATCHED)]
    for pair in (records, records[::-1]):
        visual = {
            f"sq-{n:02d}": MultimodalFindings(sub_question_id=f"sq-{n:02d}", evidence=[r])
            for n, r in enumerate(pair, start=1)
        }
        merged = build_pack({}, visual, 10_000).records[0].interpretation.readings
        assert [r.check for r in merged] == [ReadingCheck.MISMATCHED]


async def test_b8_a_quotation_that_was_not_checked_is_not_supported(backends):
    async def down(tool):
        if tool == "check_quote":
            raise tool_error(ToolErrorCode.UNAVAILABLE, "down")

    model = Script()
    outcome = await system(model, backends, before=down).start(QUESTION, config("E6", tool_retries=0), "r1")
    verdict = outcome.report.verdicts[0]
    assert verdict.label == "partial" and "could not be checked" in verdict.rationale
    assert next(c for c in verdict.checks if c.check == "quote_in_source").passed is None
    assert outcome.report.confidence == 0
    assert model.count("revision") == 0, "a new text would not help"


# --- C: answers that said more than was checked ----------------------------------------------------------------------


async def test_c1_labels_around_the_claims_say_nothing_new(backends):
    def write(request):
        return {
            "claims": [
                claim(1, TRUE, handle_of(request, "0.81")),
                claim(2, "AlphaCXR was trained on MIMIC-CXR with 227,827 studies.", handle_of(request, "227,827")),
            ],
            "sections": [{"heading": "BetaCXR reached 0.99 and is FDA approved", "claims": [1]}],
            "table": {
                "title": "The best model is approved",
                "columns": ["F1 on CheXpert", "Training data"],
                "rows": [
                    {"subject": "AlphaCXR", "cells": [{"text": "0.81", "claim": 1}, {"text": "MIMIC-CXR", "claim": 2}]},
                    {"subject": "BetaCXR", "cells": [{"text": "0.81", "claim": 1}, {"text": "PadChest", "claim": 2}]},
                    {"subject": "GammaNet", "cells": [{"text": "0.81", "claim": 1}, {"text": "", "claim": None}]},
                ],
            },
            "not_answered": "GammaCXR reached an F1 of 0.97. Its training data are not given.",
        }

    plan = {"sub_questions": [sub("AlphaCXR BetaCXR CheXpert trained studies")]}
    report = (await system(Script(planner=plan, synthesis=write), backends).start(QUESTION, CONFIGS["E1"], "r1")).report
    assert [s.heading for s in report.sections] == ["Answer"]
    table = report.tables[0]
    assert table.title == "Comparison"
    rows = {row.subject: [c.text for c in row.cells] for row in table.rows}
    assert rows == {"AlphaCXR": ["0.81", "MIMIC-CXR"], "BetaCXR": [c.text for c in report.claims]}
    assert report.abstention_reason == "Its training data are not given."


async def test_c1_ordinary_labels_are_kept(backends):
    def write(request):
        return {
            "claims": [claim(1, TRUE, handle_of(request, "0.81"))],
            "sections": [{"heading": "Results on CheXpert", "claims": [1]}],
            "not_answered": "The papers do not report the AUROC of AlphaCXR.",
        }

    report = (await system(Script(synthesis=write), backends).start(QUESTION, CONFIGS["E1"], "r1")).report
    assert report.sections[0].heading == "Results on CheXpert"
    assert report.abstention_reason == "The papers do not report the AUROC of AlphaCXR."


async def test_c2_x4_a_failing_single_agent_does_not_look_like_a_refusal(backends):
    broken = LLMError("invalid_output", "nonsense")
    first = await system(Script(single_agent=broken), backends).start(QUESTION, CONFIGS["S1"], "r1")
    assert first.report.status == "answered", "the question itself is searched, as the five roles do"
    assert "invalid_output" in {e.code for e in first.errors}

    later = Script(single_agent=[{"action": "search_passages", "arguments": {"query": QUESTION}}, broken])
    second = await system(later, backends).start(QUESTION, CONFIGS["S1"], "r1")
    assert second.report.status == "answered", "the best passages are kept without a decision"

    timeout = Script(single_agent=[LLMError("timeout", "slow"), {"action": "finish"}])
    third = await system(timeout, backends).start(QUESTION, CONFIGS["S1"], "r1")
    assert third.report.status == "answered" and timeout.count("single_agent") == 2 and not third.errors

    async def down(tool):
        if tool == "search_passages":
            raise tool_error(ToolErrorCode.UNAVAILABLE, "down")

    nothing = system(Script(single_agent=broken), backends, before=down)
    failed = await nothing.start(QUESTION, config("S1", tool_retries=0), "r1")
    assert failed.report is None and failed.failure.code == "retrieval_unavailable"


async def test_c3_an_experiment_stops_when_a_part_never_works(backends):
    plan = {"sub_questions": [sub(QUESTION, "figure", "graph", entity_names=["AlphaCXR"])]}

    class NotFound:
        async def read(self, element, question=None):
            raise LLMError("http_404", "model not found")

    with pytest.raises(RunFailed, match="read none of the figures") as caught:
        await runner(Script(planner=plan), backends, NotFound()).answer("AlphaCXR figure", CONFIGS["E5"], "r1")
    assert caught.value.code == "vision_unavailable" and caught.value.usage, "what it cost is known"

    async def bug(*_):
        raise RuntimeError("driver bug")

    backends.graph.resolve = bug
    run, _ = await runner(Script(planner=plan), backends).answer(QUESTION, CONFIGS["E4"], "r2")
    assert run.status == "completed" and "tool_crashed" in {e.code for e in run.errors}, (
        "it concerns this question only"
    )


async def test_a_refused_picture_does_not_stop_an_experiment(backends):
    class Refused:
        async def read(self, element, question=None):
            raise LLMError("http_400", "refused by the content filter")

    plan = {"sub_questions": [sub("Architecture of AlphaCXR 0.81 CheXpert", "figure")]}
    run, _ = await runner(Script(planner=plan), backends, Refused()).answer(QUESTION, CONFIGS["E5"], "r1")
    assert run.status == "completed" and "vision_failed" in {e.code for e in run.errors}


def test_only_entities_that_can_narrow_it_go_into_a_question_about_a_metric():
    query = graph_query(CONFIGS["E4"], ["metric:auroc", "finding:x", "author:y", "model:gpt-4"])
    assert query.entity_ids == ["metric:auroc", "model:gpt-4"]


async def test_c3_one_unreadable_figure_does_not_stop_an_experiment_but_is_recorded(backends):
    class Unreadable:
        async def read(self, element, question=None):
            raise LLMError("invalid_output", "not JSON")

    plan = {"sub_questions": [sub("Architecture of AlphaCXR 0.81 CheXpert", "figure")]}
    run, _ = await runner(Script(planner=plan), backends, Unreadable()).answer(QUESTION, CONFIGS["E5"], "r1")
    assert run.status == "completed" and "vision_failed" in {e.code for e in run.errors}
    assert any("none of them could be read" in note for note in run.report.notes)


async def test_c4_a_value_that_only_the_vision_model_saw_is_marked(backends):
    plan = {"sub_questions": [sub("Accuracy of BetaCXR by class", "figure")]}
    text = "BetaCXR reaches about 0.66 for class 1."
    model = Script(planner=plan, synthesis=lambda r: {"claims": [claim(1, text, handle_of(r, "0.66"), kind="visual")]})
    for name in ("E5", "E6"):
        report = (await system(model, backends).start("Accuracy of BetaCXR?", CONFIGS[name], name)).report
        assert report.claims[0].unconfirmed_reading
    plain = (await system(Script(), backends).start(QUESTION, CONFIGS["E6"], "r")).report
    assert not plain.claims[0].unconfirmed_reading
    words = Claim(claim_id="cl-001", kind="visual", text="The encoder feeds a decoder.", evidence_ids=[])
    assert rests_on_a_reading(words, [_figure()])


def two_claims(request):
    source = handle_of(request, "0.81")
    return {
        "claims": [claim(1, TRUE, source), claim(2, "AlphaCXR reached an F1 score of 0.93 on CheXpert.", source)],
        "table": {
            "title": "Results",
            "columns": ["F1", "Later F1"],
            "rows": [{"subject": "AlphaCXR", "cells": [{"text": "0.81", "claim": 1}, {"text": "0.93", "claim": 2}]}],
        },
    }


async def reviewed(model, backends, review: HumanReview):
    agents = system(model, backends)
    first = await agents.start(QUESTION, CONFIGS["E6"], "r1", require_review=True)
    return first.report, await agents.resume(CONFIGS["E6"], "r1", review)


async def test_c5_c9_c12_approval_keeps_the_note_about_what_was_left_out(backends):
    model = Script(synthesis=two_claims, revision={"changes": []})
    before, outcome = await reviewed(model, backends, HumanReview(action="approve"))
    for report in (before, outcome.report):
        assert (report.status, report.left_out) == ("partial", 1)
        assert "1 drafted statements were left out" in report.abstention_reason
        cell = report.tables[0].rows[0].cells[1]
        assert (cell.text, cell.state, cell.claim_id) == ("removed: not supported", "not_supported", None)
    assert [v.label for v in outcome.verification.verdicts] == ["supported", "unsupported"], "both verdicts are kept"


async def test_c5_approving_an_abstention_keeps_its_reason(backends):
    wrong = Script(synthesis=lambda r: {"claims": [two_claims(r)["claims"][1]]}, revision={"changes": []})
    before, outcome = await reviewed(wrong, backends, HumanReview(action="approve"))
    assert before.status == "abstained" and outcome.report == before


async def test_c12_what_a_person_removes_is_named_as_such(backends):
    good = Script(synthesis=lambda r: {**two_claims(r), "claims": [claim(n, TRUE, "E1") for n in (1, 2)]})
    edits = [ClaimEdit(claim_id="cl-002", action="remove")]
    _, outcome = await reviewed(good, backends, HumanReview(action="approve", edits=edits))
    assert outcome.report.status == "answered" and outcome.report.left_out == 1
    assert outcome.report.tables[0].rows[0].cells[1].state == "removed_in_review"
    assert outcome.report.notes == ["Statements removed in review: 1."]


async def test_c8_a_cell_follows_its_rewritten_claim(backends):
    def write(request):
        text = "AlphaCXR reached an F1 score of 0.8 on CheXpert."
        rows = [{"subject": "AlphaCXR", "cells": [{"text": "0.8", "claim": 1}]}]
        table = {"title": "Results", "columns": ["F1"], "rows": rows}
        return {"claims": [claim(1, text, handle_of(request, "0.81"))], "table": table}

    model = Script(synthesis=write, revision={"changes": [{"number": 1, "action": "rewrite", "text": TRUE}]})
    report = (await system(model, backends).start(QUESTION, CONFIGS["E6"], "r1")).report
    assert report.claims[0].text == report.tables[0].rows[0].cells[0].text == TRUE


async def test_c9_claims_the_writer_took_back_are_counted(backends):
    def write(request):
        source = handle_of(request, "0.81")
        return {"claims": [claim(1, TRUE, source), *(claim(n, f"AlphaCXR reached 0.9{n}.", source) for n in (2, 3, 4))]}

    changes = [{"number": n, "action": "remove"} for n in (2, 3, 4)]
    outcome = await system(Script(synthesis=write, revision={"changes": changes}), backends).start(
        QUESTION, CONFIGS["E6"], "r1"
    )
    assert (outcome.report.status, outcome.report.left_out) == ("partial", 3)
    assert [v.label.value for v in outcome.state["first_verification"].verdicts] == ["supported"] + ["unsupported"] * 3
    assert len(outcome.verification.verdicts) == 4 and len(outcome.state["first_draft"].claims) == 4


async def test_c10_a_dead_text_search_is_not_an_absence(backends):
    async def down(tool):
        if tool == "search_passages":
            raise tool_error(ToolErrorCode.UNAVAILABLE, "down")

    plan = {"sub_questions": [sub("ultrasound", "figure")]}
    agents = system(Script(planner=plan), backends, FakeReader(answerable=False), down)
    outcome = await agents.start("ultrasound?", config("E5", tool_retries=0), "r1")
    assert outcome.report is None and outcome.failure.code == "retrieval_unavailable"


async def test_c11_parts_and_statements_over_the_limit_are_named(backends):
    parts = [sub(f"Which F1 score did AlphaCXR reach on CheXpert in part {n}?") for n in "ABCDEFG"]
    model = Script(planner={"sub_questions": parts})
    outcome = await system(model, backends).start(QUESTION, CONFIGS["E1"], "r1")
    assert outcome.report.status == "partial"
    for part in ("in part F?", "in part G?"):
        assert part in outcome.report.abstention_reason and part in prompt(model, "synthesis")
    assert "plan_cut" in {e.code for e in outcome.errors}

    outcome = await system(Script(synthesis=many_claims(25)), backends).start(QUESTION, CONFIGS["E1"], "r2")
    assert (outcome.report.status, outcome.report.left_out, len(outcome.report.claims)) == ("partial", 5, 20)
    assert "limit of 20 statements" in outcome.report.abstention_reason


async def test_c16_a_reviewed_answer_no_longer_says_that_there_is_none(backends):
    model = Script(
        synthesis={"abstain": True, "not_answered": "The papers do not report any F1 score."},
        revision=lambda r: {"new_claims": [claim(1, TRUE, handle_of(r, "0.81"))]},
    )
    _, outcome = await reviewed(model, backends, HumanReview(action="revise", comment="It is in PMC1"))
    assert (outcome.report.status, outcome.report.abstention_reason) == ("answered", None)


def test_c16_a_range_of_handles_names_all_of_them():
    pack = EvidencePack([EvidenceRecord.from_chunk(c) for p in ("PMC1", "PMC2") for c in make_paper(p)[2]])
    for text in ("E1-E3", "E1-3", "[E1 to E3]", "E1–E3"):
        known, unknown = pack.resolve([text])
        assert [pack.handles[i] for i in known] == ["E1", "E2", "E3"] and unknown == []


async def test_c16_a_graph_fact_without_its_source_is_not_shown(backends):
    found = await backends.graph.query(None)
    findings = EvidenceFindings(
        sub_question_id="sq-01", evidence=found.evidence[:1], graph_paths=found.paths, sufficient=True
    )
    text = build_pack({"sq-01": findings}, {}, 8000).render()
    assert "AlphaCXR -EVALUATED_ON-> CheXpert [E1]" in text and "BetaCXR" not in text


def test_a_table_text_is_only_dropped_when_its_figure_record_is_shown():
    figure, chunk = make_paper("PMC1")[1].element("PMC1-fig-1"), make_paper("PMC1")[2][0]
    element = figure.model_copy(update={"kind": ElementKind.TABLE, "text": "AUC 0.93"})
    reading = VisualInterpretation(element_id=element.element_id, model="m", prompt_sha="s", description="long " * 500)
    visual = EvidenceRecord.from_visual(element, reading)
    spans = [chunk.spans[0].model_copy(update={"element_id": element.element_id, "end": 8})]
    flat = EvidenceRecord.from_chunk(
        chunk.model_copy(update={"kind": "table_text", "text": "AUC 0.93", "spans": spans})
    )
    text = {"sq-01": EvidenceFindings(sub_question_id="sq-01", evidence=[flat], sufficient=True)}
    seen = {"sq-01": MultimodalFindings(sub_question_id="sq-01", evidence=[visual])}
    assert build_pack(text, seen, cost_of(flat) + 20).records == [flat]
    assert build_pack(text, seen, 10_000).records == [visual]


# --- D4 and the experiment check -------------------------------------------------------------------------------------


async def test_d4_the_single_agent_stays_inside_the_chosen_papers(backends):
    steps = [{"action": "look_at_visual", "arguments": {"element_id": "PMC2-fig-1"}}, {"action": "finish"}]
    model, reader = Script(single_agent=steps), FakeReader()
    outcome = await system(model, backends, reader).start(QUESTION, CONFIGS["S1"], "r1", ["PMC1"])
    assert reader.seen == [] and {e.paper_id for e in outcome.report.evidence} == {"PMC1"}
    assert "is not in the papers that the user chose" in model.requests[1].user


async def test_d4_the_handle_of_a_kept_item_does_not_name_a_new_one(backends):
    steps = [
        {"action": "search_passages", "arguments": {"query": "AlphaCXR CheXpert F1 score"}},
        {"action": "search_passages", "arguments": {"query": "PadChest BetaCXR trained"}, "keep": ["N1"]},
        {"action": "finish", "keep": ["E1"]},
    ]
    outcome = await system(Script(single_agent=steps), backends).start(QUESTION, CONFIGS["S1"], "r1")
    assert [r.quote for f in outcome.state["findings"].values() for r in f.evidence] == [TRUE]


async def test_d4_the_single_agent_is_told_when_its_evidence_does_not_fit(backends):
    for n, chunk in enumerate(backends.passages.chunks):
        chunk.text = f"{chunk.text} AlphaCXR {n} " + "word " * 700
        chunk.spans[0].end = len(chunk.text)
    everything = [{"action": "search_passages", "arguments": {"query": "AlphaCXR"}}]
    everything.append(lambda r: {"action": "search_papers", "keep": [h for h in shown_handles(r) if h[0] == "N"]})
    model = Script(single_agent=[*everything, {"action": "finish"}])
    await system(model, backends).start(QUESTION, config("S1", max_evidence_tokens=2500), "r1")
    assert "more kept items do not fit" in [r for r in model.requests if r.prompt_name == "single_agent"][2].user


async def test_x3_x10_the_single_agent_gets_the_paper_list_once_and_only_usable_tools(backends):
    steps = [{"action": "search_passages", "arguments": {"query": "AlphaCXR"}}, {"action": "finish", "keep": ["N1"]}]
    model = Script(single_agent=steps)
    await system(model, backends).start(QUESTION, CONFIGS["S1"], "r1")
    first, second = (r.user for r in model.requests if r.prompt_name == "single_agent")
    assert "PMC1 (2025) A chest X-ray model" in first and "PMC1 (2025) A chest X-ray model" not in second
    assert "- get_passage(" not in first and "- search_papers(" in first


async def test_x10_every_setup_may_read_the_same_number_of_figures(backends):
    look = {"action": "look_at_visual", "arguments": {"element_id": "PMC1-fig-1"}}
    reader = FakeReader()
    outcome = await system(Script(single_agent=look), backends, reader).start(QUESTION, CONFIGS["S1"], "r1")
    assert len(reader.seen) == 2 * CONFIGS["E6"].budget.max_subquestions == 10
    assert any(e.code == "budget" and "readings" in e.message for e in outcome.errors)


async def test_x9_the_writer_is_not_told_that_a_read_figure_is_missing(backends):
    judged = {"relevant": ["E1"], "sufficient": False, "missing": "The accuracy in the figure."}
    plan = {"sub_questions": [sub("Accuracy of BetaCXR by class", "figure")]}
    model = Script(planner=plan, evidence=judged, synthesis={"abstain": True})
    await system(model, backends).start("Accuracy?", CONFIGS["E5"], "r1")
    notes = prompt(model, "synthesis").split("Evidence:")[0]
    assert "Still missing" not in notes and "Not found in the text, but a figure or table was read" in notes


async def test_x14_the_graph_is_only_asked_when_the_plan_wants_relationships(backends):
    for needs, asked in ((["text"], False), (["text", "graph"], True)):
        plan = {"sub_questions": [sub(QUESTION, *needs, entity_names=["CheXpert"])]}
        outcome = await system(Script(planner=plan), backends).start(QUESTION, CONFIGS["E4"], "r1")
        assert any(c.tool == "query_graph" for c in outcome.tool_calls) == asked


async def test_x1_every_search_counts_the_same_in_the_ranking(backends):
    """The graph, the round and the kind of agent change nothing about the ranking of the same searches."""
    queries = ["AlphaCXR CheXpert", "BetaCXR PadChest trained"]
    plan = {"sub_questions": [{"text": queries[0], "needs": ["text", "graph"], "search_queries": queries[1:]}]}
    plan["sub_questions"][0]["entity_names"] = ["CheXpert"]
    steps = [{"action": "search_passages", "arguments": {"query": q}} for q in queries]
    model = Script(planner=plan, single_agent=[*steps, {"action": "finish", "keep": ["N1"]}])
    ranked = [(await system(model, backends).start(QUESTION, CONFIGS[n], n)).retrieved.chunk_ids for n in ("E3", "E4")]
    alone = (await system(model, backends).start(QUESTION, CONFIGS["S1"], "S1")).retrieved.chunk_ids
    assert ranked[0] == ranked[1] == alone and len(alone) > 3


async def test_x8_the_record_of_a_run_has_the_model_settings(backends):
    run, _ = await runner(Script(), backends).answer(QUESTION, CONFIGS["E6"], "r1")
    settings = run.manifest.model_settings
    assert settings["llm.temperature"] == "0" and "thinking" in settings["vlm.extra_body"]
    assert not any("key" in name for name in settings)
    assert run.evidence_shown and run.first_draft and run.first_verification and run.verification
    assert (run.answer_status, run.draft_version) == ("answered", 1)
