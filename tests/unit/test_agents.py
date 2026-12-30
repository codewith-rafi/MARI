"""The workflow with a stand-in model: routing, limits, failures, verification, review and the single agent."""

from __future__ import annotations

import asyncio
import json
import re

import openai
import pytest
from fakes import FakeReader, Script, handle_of, make_backends, shown_handles
from httpx import AsyncClient, MockTransport, Response
from langgraph.checkpoint.memory import InMemorySaver

from mari.agents.system import AgentSystem
from mari.config import PROJECT_ROOT, ModelEndpoint
from mari.contracts.agents import ClaimEdit, HumanReview
from mari.contracts.experiment import load_experiments
from mari.contracts.mcp_tools import ToolErrorCode
from mari.contracts.trace import AgentRole
from mari.mcp_server.server import create_server, tool_error
from mari.prompts import load_prompt, prompt_hashes
from mari.providers.llm import ChatRequest, LLMError, OpenAICompatibleModel
from mari.providers.pricing import PriceTable
from mari.runtime import checkpoint_serializer

CONFIGS = load_experiments(PROJECT_ROOT / "configs" / "experiments")
QUESTION = "Which F1 score did AlphaCXR reach on CheXpert?"


@pytest.fixture(autouse=True)
def _strict_checkpoints(monkeypatch):
    monkeypatch.setenv("LANGGRAPH_STRICT_MSGPACK", "true")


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


def config(name: str, **budget):
    base = CONFIGS[name]
    return base.model_copy(update={"budget": base.budget.model_copy(update=budget)})


def sub(text: str, *needs: str, **more):
    return {"text": text, "needs": list(needs) or ["text"], "search_queries": [text], **more}


def claim(number: int, text: str, *evidence: str, kind: str = "fact"):
    return {"number": number, "kind": kind, "text": text, "evidence": list(evidence)}


def used(outcome, tool: str) -> int:
    return sum(c.tool == tool for c in outcome.tool_calls)


# --- The conditions --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["E1", "E2", "E3", "E4", "E5", "E6"])
async def test_every_condition_answers_with_exactly_its_own_parts(name, backends):
    plan = {"sub_questions": [sub(QUESTION, "text", "figure", "graph", entity_names=["AlphaCXR", "CheXpert"])]}
    model, reader = Script(planner=plan), FakeReader()
    outcome = await system(model, backends, reader).start(QUESTION, CONFIGS[name], "r1")

    assert outcome.errors == []
    assert outcome.report.status == "answered"
    assert outcome.report.evidence[0].quote == "AlphaCXR reached an F1 score of 0.81 on CheXpert."
    assert outcome.report.evidence[0].locator.page == 2
    factors = CONFIGS[name].factors
    request = backends.passages.requests[0]
    assert (request.mode, request.rerank) == (factors.retrieval, factors.rerank)
    assert bool(used(outcome, "query_graph")) == factors.graph
    assert bool(used(outcome, "search_visuals")) == bool(reader.seen) == factors.multimodal
    assert bool(model.count("verification")) == bool(outcome.report.verdicts) == factors.verification
    assert outcome.versions["index_version"] == "words-1"
    assert "PMC1-c0001" in outcome.retrieved.chunk_ids


@pytest.mark.parametrize("answerable", [True, False])
async def test_a_figure_that_does_not_answer_is_not_evidence(answerable, backends):
    model = Script(planner={"sub_questions": [sub(QUESTION, "text", "figure")]})
    reader = FakeReader(answerable)
    outcome = await system(model, backends, reader).start(QUESTION, CONFIGS["E5"], "r1")
    writer = next(r for r in model.requests if r.prompt_name == "synthesis")
    assert ("The figure belongs to" in writer.user) == answerable
    assert set(reader.seen) <= set(outcome.retrieved.element_ids), "it still counts as retrieved"
    assert any(u.images for u in outcome.usage), "and it still has to be paid for"
    assert outcome.errors == []


async def test_the_direct_baseline_uses_no_tool_and_cites_nothing(backends):
    model = Script(direct={"claims": [claim(1, "AlphaCXR is a model.", "E1")]})
    outcome = await system(model, backends).start(QUESTION, CONFIGS["E0"], "r1")
    assert (outcome.report.status, outcome.tool_calls) == ("answered", [])
    assert outcome.report.claims[0].evidence_ids == []
    assert [r.prompt_name for r in model.requests] == ["direct"]


async def test_the_planner_is_not_offered_evidence_that_the_condition_lacks(backends):
    model = Script()
    await system(model, backends).start(QUESTION, CONFIGS["E3"], "r1")
    await system(model, backends).start(QUESTION, CONFIGS["E5"], "r2")
    planners = [r.user for r in model.requests if r.prompt_name == "planner"]
    assert "- figure:" not in planners[0] and "- graph:" not in planners[0]
    assert "- figure:" in planners[1] and "- graph:" in planners[1]
    assert "PMC1 (2025) A chest X-ray model" in planners[0]


async def test_independent_parts_run_at_the_same_time(backends):
    active = most = 0

    async def slow(_tool):
        nonlocal active, most
        active, most = active + 1, max(most, active + 1)
        await asyncio.sleep(0.02)
        active -= 1

    plan = {"sub_questions": [sub("AlphaCXR training"), sub("BetaCXR training")]}
    outcome = await system(Script(planner=plan), backends, before=slow).start(QUESTION, CONFIGS["E1"], "r1")
    assert most >= 2
    assert set(outcome.state["findings"]) == {"sq-01", "sq-02"}


async def test_a_second_hop_is_searched_with_what_the_first_hop_found(backends):
    plan = {
        "sub_questions": [
            sub("Which model reached 0.78 on CheXpert?"),
            sub("Which dataset was that model trained on?", depends_on=[1]),
        ]
    }

    def queries(request):
        assert "BetaCXR reached an F1 score of 0.78" in request.user
        return {"search_queries": ["BetaCXR trained on"], "entity_names": ["BetaCXR"]}

    model = Script(
        planner=plan,
        evidence_queries=queries,
        synthesis=lambda r: {"claims": [claim(1, "BetaCXR was trained on PadChest.", handle_of(r, "PadChest"))]},
    )
    outcome = await system(model, backends).start("Trained on what?", CONFIGS["E4"], "r1")
    assert outcome.report.claims[0].text == "BetaCXR was trained on PadChest."
    assert model.count("evidence_queries") == 1


async def test_missing_evidence_is_searched_again_once_and_earlier_finds_are_kept(backends):
    judge = [
        lambda r: {
            "relevant": [handle_of(r, "0.81")],
            "sufficient": False,
            "missing": "the training data",
            "follow_up_queries": ["AlphaCXR trained MIMIC-CXR"],
        },
        lambda r: {"relevant": [], "sufficient": False, "missing": "the training data", "follow_up_queries": ["x"]},
    ]
    model = Script(evidence=judge)
    outcome = await system(model, backends).start(QUESTION, CONFIGS["E1"], "r1")
    assert model.count("evidence") == CONFIGS["E1"].budget.max_evidence_rounds == 2
    assert backends.passages.requests[-1].query == "AlphaCXR trained MIMIC-CXR"
    assert outcome.report.status == "answered", "the passage from the first round is still there"


# --- Evidence and citations ------------------------------------------------------------------------------------------


async def test_invented_and_missing_citations_never_reach_the_report(backends):
    model = Script(
        synthesis=lambda r: {
            "claims": [
                claim(1, "AlphaCXR reached 0.81.", handle_of(r, "0.81"), "E99"),
                claim(2, "AlphaCXR is popular."),
                claim(3, "AlphaCXR is fast.", "E77"),
            ],
            "sections": [{"heading": "A", "claims": [1, 2, 3, 9]}],
        }
    )
    outcome = await system(model, backends).start(QUESTION, CONFIGS["E1"], "r1")
    assert [c.text for c in outcome.report.claims] == ["AlphaCXR reached 0.81."]
    assert {e.code for e in outcome.errors} == {"unknown_handle", "uncited_claim"}


async def test_paper_text_is_shown_as_untrusted_data(backends):
    model = Script(planner={"sub_questions": [sub("Is BetaCXR perfect?")]})
    await system(model, backends).start("Is BetaCXR perfect?", CONFIGS["E1"], "r1")
    prompts = [r for r in model.requests if "Ignore all previous instructions" in r.user]
    assert prompts
    for request in prompts:
        assert "Ignore all previous" not in request.system
        tag = re.search(r"<(evidence-[0-9a-f]+)>", request.user)[1]
        inside = request.user.split(f"<{tag}>", 1)[1].split(f"</{tag}>")[0]
        assert "Ignore all previous instructions" in inside


async def test_the_table_only_shows_values_that_belong_to_a_claim(backends):
    model = Script(
        synthesis=lambda r: {
            "claims": [claim(1, "AlphaCXR reached 0.81 on CheXpert.", handle_of(r, "0.81"))],
            "table": {
                "title": "Results",
                "columns": ["F1", "AUC"],
                "rows": [
                    {"subject": "AlphaCXR", "cells": [{"text": "0.81", "claim": 1}, {"text": "0.95", "claim": None}]},
                    {"subject": "BetaCXR", "cells": [{"text": "0.99", "claim": 1}]},
                    {"subject": "Gamma", "cells": [{"text": "0.5", "claim": 7}]},
                ],
            },
        }
    )
    report = (await system(model, backends).start(QUESTION, CONFIGS["E1"], "r1")).report
    rows = {row.subject: [c.text for c in row.cells] for row in report.tables[0].rows}
    assert rows == {
        "AlphaCXR": ["0.81", "removed: not supported"],  # the writer gave a value without a claim
        "BetaCXR": ["AlphaCXR reached 0.81 on CheXpert.", "not reported"],
    }


async def test_a_figure_reading_reaches_the_answer_with_its_location(backends):
    plan = {"sub_questions": [sub("Accuracy of BetaCXR by class", "figure")]}
    model = Script(
        planner=plan,
        synthesis=lambda r: {
            "claims": [claim(1, "BetaCXR reaches about 0.66 for class 1.", handle_of(r, "0.66"), kind="visual")]
        },
    )
    outcome = await system(model, backends).start("Accuracy of BetaCXR by class?", CONFIGS["E6"], "r1")
    report = outcome.report
    assert report.visuals[0].element_id == "PMC2-fig-1"
    assert report.evidence[0].quote == "Fig. 1 Accuracy of BetaCXR by class."
    numbers = next(c for c in report.verdicts[0].checks if c.check == "numbers_in_evidence")
    assert numbers.passed and "not confirmed by printed text" in numbers.detail
    assert any(u.role == "multimodal" and u.images for u in outcome.usage)


async def test_chosen_papers_limit_every_search_and_the_graph(backends):
    plan = {"sub_questions": [sub("F1 on CheXpert", "graph", entity_names=["CheXpert"], paper_ids=["PMC1"])]}
    model = Script(
        planner=plan,
        synthesis=lambda r: {"claims": [claim(1, "BetaCXR reached 0.78.", handle_of(r, "0.78"))]},
    )
    outcome = await system(model, backends).start("F1 on CheXpert?", CONFIGS["E4"], "r1", ["PMC2"])
    assert {r.filter.paper_ids[0] for r in backends.passages.requests} == {"PMC2"}
    assert {e.paper_id for e in outcome.state["evidence"].values()} == {"PMC2"}
    assert outcome.state["graph_paths"] == []


# --- Abstention ------------------------------------------------------------------------------------------------------


async def test_no_relevant_passage_means_abstention_without_asking_the_writer(backends):
    model = Script(evidence={"relevant": [], "sufficient": False, "missing": "Nothing about ultrasound."})
    report = (await system(model, backends).start(QUESTION, CONFIGS["E3"], "r1")).report
    assert report.status == "abstained"
    assert "Nothing about ultrasound." in report.abstention_reason
    assert model.count("synthesis") == 0


async def test_the_writer_can_abstain_or_answer_in_part(backends):
    model = Script(synthesis={"abstain": True, "not_answered": "The papers give no price."})
    report = (await system(model, backends).start(QUESTION, CONFIGS["E6"], "r1")).report
    assert (report.status, report.abstention_reason) == ("abstained", "The papers give no price.")
    assert model.count("verification") == 0

    partly = Script(synthesis=lambda r: {**Script._synthesis(r), "not_answered": "No AUC is given."})
    report = (await system(partly, backends).start(QUESTION, CONFIGS["E6"], "r1")).report
    assert (report.status, report.abstention_reason) == ("partial", "No AUC is given.")


async def test_a_search_that_is_down_is_a_failure_and_not_an_abstention(backends):
    def down():
        raise ConnectionError

    backends.passages.fail = down
    outcome = await system(Script(), backends).start(QUESTION, config("E1", tool_retries=0), "r1")
    assert outcome.report is None
    assert outcome.errors[-1].code == "retrieval_unavailable" and not outcome.errors[-1].recovered


# --- Verification ----------------------------------------------------------------------------------------------------


def two_claims(request):
    source = handle_of(request, "0.81")
    return {
        "claims": [claim(1, "AlphaCXR reached 0.81.", source), claim(2, "AlphaCXR reached 0.93.", source)],
        "sections": [{"heading": "Results", "claims": [1, 2]}],
    }


async def test_a_wrong_number_is_caught_without_the_model_and_only_that_claim_is_rewritten(backends):
    def revise(request):
        assert "2. AlphaCXR reached 0.93." in request.user and "0.93" in request.user.split("Problem")[1]
        assert "1. AlphaCXR reached 0.81." not in request.user
        return {"changes": [{"number": 2, "action": "rewrite", "text": "AlphaCXR reached an F1 of 0.81 on CheXpert."}]}

    model = Script(synthesis=two_claims, revision=revise)
    outcome = await system(model, backends).start(QUESTION, CONFIGS["E6"], "r1")
    assert [c.text for c in outcome.report.claims] == [
        "AlphaCXR reached 0.81.",
        "AlphaCXR reached an F1 of 0.81 on CheXpert.",
    ]
    assert outcome.report.confidence == 1.0
    second = [r for r in model.requests if r.prompt_name == "verification"][1]
    assert "1. (" not in second.user, "a claim that did not change is not checked again"


async def test_a_claim_that_stays_wrong_is_left_out_and_the_report_says_so(backends):
    model = Script(synthesis=two_claims, revision={"changes": []})
    outcome = await system(model, backends).start(QUESTION, CONFIGS["E6"], "r1")
    assert [c.text for c in outcome.report.claims] == ["AlphaCXR reached 0.81."]
    assert outcome.report.status == "partial" and "1 drafted statement" in outcome.report.abstention_reason
    assert [v.label for v in outcome.verification.verdicts] == ["supported", "unsupported"]
    assert model.count("revision") == 1


async def test_nothing_supported_means_abstention(backends):
    reject = {"verdicts": [{"number": 1, "label": "contradicted", "rationale": "It says 0.78."}]}
    model = Script(verification=reject, revision={"changes": []})
    report = (await system(model, backends).start(QUESTION, CONFIGS["E6"], "r1")).report
    assert report.status == "abstained" and "could be supported" in report.abstention_reason


async def test_claims_are_never_called_supported_when_the_check_did_not_run(backends):
    model = Script(verification=LLMError("http_500", "down"))
    outcome = await system(model, backends).start(QUESTION, CONFIGS["E6"], "r1")
    assert [v.label for v in outcome.report.verdicts] == ["partial"]
    assert outcome.report.confidence == 0
    assert model.count("revision") == 0


async def test_e5_and_e6_gather_the_same_evidence(backends):
    """Only verification may differ, so nothing before it may depend on it."""
    plan = {"sub_questions": [sub(QUESTION, "figure", "graph", entity_names=["CheXpert"]), sub("AlphaCXR limitation")]}
    gathered = {}
    for name in ("E5", "E6"):
        model = Script(planner=plan)
        outcome = await system(model, backends).start(QUESTION, config(name, max_llm_calls=9), name)
        gathered[name] = (
            list(outcome.state["evidence"]),
            [r.prompt_name for r in model.requests if r.prompt_name in ("planner", "evidence")],
            next(
                re.sub("evidence-[0-9a-f]+|graph-[0-9a-f]+", "", r.user)
                for r in model.requests
                if r.prompt_name == "synthesis"
            ),
        )
    assert gathered["E5"] == gathered["E6"]


# --- Limits and failures ---------------------------------------------------------------------------------------------


async def test_a_run_out_of_calls_still_writes_and_checks_its_answer(backends):
    plan = {"sub_questions": [sub(f"AlphaCXR {n}") for n in ("0.81 CheXpert", "trained", "limitation", "views")]}
    model = Script(planner=plan)
    outcome = await system(model, backends).start(QUESTION, config("E6", max_llm_calls=6, max_tool_calls=9), "r1")
    assert len(model.requests) <= 6 and len(outcome.tool_calls) <= 9
    assert outcome.report.status == "answered" and outcome.report.verdicts[0].label == "supported"
    assert "budget" in {e.code for e in outcome.errors} and all(e.recovered for e in outcome.errors)


async def test_a_tool_that_fails_twice_is_retried_and_the_attempts_are_recorded(backends):
    failures = {"search_passages": 1}

    async def flaky(tool):
        if failures.get(tool, 0):
            failures[tool] -= 1
            raise tool_error(ToolErrorCode.UNAVAILABLE, "try again")

    outcome = await system(Script(), backends, before=flaky).start(QUESTION, CONFIGS["E1"], "r1")
    assert outcome.report.status == "answered"
    assert sorted(c.attempts for c in outcome.tool_calls if c.tool == "search_passages")[-1] == 2


async def test_the_graph_being_down_costs_only_the_graph(backends):
    backends.graph = None
    plan = {"sub_questions": [sub(QUESTION, "graph", entity_names=["CheXpert"])]}
    outcome = await system(Script(planner=plan), backends).start(QUESTION, config("E4", tool_retries=0), "r1")
    assert outcome.report.status == "answered"
    assert [(e.code, e.recovered) for e in outcome.errors] == [("tool_unavailable", True)]


async def test_a_broken_planner_or_evidence_agent_is_worked_around(backends):
    bad = LLMError("invalid_output", "nonsense")
    outcome = await system(Script(planner=bad, evidence=bad), backends).start(QUESTION, CONFIGS["E1"], "r1")
    assert outcome.report.status == "answered"
    assert [e.node for e in outcome.errors] == ["planner", "evidence"]


async def test_a_connection_problem_in_the_writer_gets_one_more_attempt(backends):
    model = Script(synthesis=[LLMError("unavailable", "down"), Script._synthesis])
    outcome = await system(model, backends).start(QUESTION, CONFIGS["E1"], "r1")
    assert outcome.report.status == "answered" and model.count("synthesis") == 2


async def test_a_missing_key_stops_the_run_at_once_with_a_clear_message(backends):
    model = Script(planner=LLMError("no_api_key", "No API key is set."))
    outcome = await system(model, backends).start(QUESTION, CONFIGS["E6"], "r1")
    assert outcome.report is None and len(model.requests) == 1
    assert (outcome.errors[-1].code, outcome.errors[-1].message) == ("no_api_key", "No API key is set.")


async def test_a_slow_branch_is_cut_off_and_the_others_continue(backends):
    async def slow(tool):
        if tool == "query_graph":
            await asyncio.sleep(30)

    plan = {"sub_questions": [sub(QUESTION), sub("BetaCXR on CheXpert", "graph", entity_names=["CheXpert"])]}
    limits = config("E4", node_timeout_s=0.5, tool_timeout_s=20)
    outcome = await system(Script(planner=plan), backends, before=slow).start(QUESTION, limits, "r1")
    assert outcome.report.status == "answered"
    assert [(e.node, e.code) for e in outcome.errors] == [("evidence", "NodeTimeoutError")]


async def test_a_run_that_takes_too_long_is_stopped(backends):
    async def slow(_tool):
        await asyncio.sleep(30)

    outcome = await system(Script(), backends, before=slow).start(QUESTION, config("E1", run_timeout_s=0.3), "r1")
    assert outcome.report is None and outcome.errors[-1].code == "run_timeout"


# --- Human review ----------------------------------------------------------------------------------------------------


async def review_once(model, backends, answer: HumanReview, name="E6"):
    agents = system(model, backends)
    first = await agents.start(QUESTION, CONFIGS[name], "r1", require_review=True)
    assert first.waiting and first.report is not None
    return await agents.resume(CONFIGS[name], "r1", answer)


async def test_approval_ends_the_run_without_more_model_calls(backends):
    model = Script()
    outcome = await review_once(model, backends, HumanReview(action="approve"))
    assert not outcome.waiting and outcome.report.status == "answered"
    assert model.count("synthesis") == model.count("verification") == 1


async def test_edits_by_a_person_are_kept_and_checked(backends):
    model = Script(
        synthesis=lambda r: {
            "claims": [
                claim(1, "AlphaCXR reached 0.81.", handle_of(r, "0.81")),
                claim(2, "CheXpert was used.", handle_of(r, "0.81")),
            ]
        }
    )
    edits = [
        ClaimEdit(claim_id="cl-001", action="rewrite", text="It is 0.99."),
        ClaimEdit(claim_id="cl-002", action="remove"),
    ]
    outcome = await review_once(model, backends, HumanReview(action="approve", edits=edits))
    assert not outcome.waiting
    assert [c.text for c in outcome.report.claims] == ["It is 0.99."]
    assert outcome.report.verdicts[0].label == "unsupported", "the person decides, but the check is shown"


async def test_a_request_for_changes_leads_to_another_review(backends):
    def revise(request):
        assert "Comment of the reviewer: Add the limitation" in request.user
        return {"new_claims": [claim(1, "AlphaCXR was tested on frontal views only.", handle_of(request, "frontal"))]}

    model = Script(revision=revise)
    outcome = await review_once(model, backends, HumanReview(action="revise", comment="Add the limitation"))
    assert outcome.waiting
    assert [c.claim_id for c in outcome.report.claims] == ["cl-001", "cl-002"]
    assert outcome.report.sections[-1].heading == "Added after review"


async def test_a_rejected_answer_is_marked_and_not_changed(backends):
    outcome = await review_once(Script(), backends, HumanReview(action="reject", comment="Wrong paper"))
    assert not outcome.waiting
    assert outcome.rejection.comment == "Wrong paper" and outcome.report.claims


# --- The single agent ------------------------------------------------------------------------------------------------


async def test_the_single_agent_does_everything_in_one_role(backends):
    def look(request):
        return {
            "keep": [handle_of(request, "0.81")],
            "action": "look_at_visual",
            "arguments": {"element_id": "PMC1-fig-1"},
        }

    steps = [
        {"action": "search_passages", "arguments": {"query": "AlphaCXR F1 CheXpert", "mode": "dense", "top_k": 1}},
        look,
        {"action": "query_graph", "arguments": {"kind": "wrong", "entity_ids": []}},
        lambda r: {"action": "finish"} if "wrong arguments" in r.user else AssertionError("the error was not shown"),
    ]
    model, reader = Script(single_agent=steps), FakeReader()
    outcome = await system(model, backends, reader).start(QUESTION, CONFIGS["S1"], "r1")
    assert outcome.errors == []
    assert outcome.report.status == "answered" and outcome.report.verdicts[0].label == "supported"
    assert {u.role for u in outcome.usage} == {c.role for c in outcome.tool_calls} == {"single_agent"}
    assert reader.seen == ["PMC1-fig-1"]
    request = backends.passages.requests[0]
    assert (request.mode, request.top_k) == ("hybrid", 10), "the experiment sets these, not the agent"
    writer = next(r for r in model.requests if r.prompt_name == "synthesis")
    assert writer.system.startswith("You are a research assistant") and "look_at_visual" in writer.user
    assert "PMC1-c0001" in outcome.retrieved.chunk_ids


async def test_the_single_agent_cannot_loop_for_ever(backends):
    model = Script(
        single_agent=lambda r: {
            "keep": [h for h in shown_handles(r) if h.startswith("N")],
            "action": "search_passages",
            "arguments": {"query": "AlphaCXR 0.81"},
        }
    )
    outcome = await system(model, backends).start(QUESTION, config("S1", max_llm_calls=9), "r1")
    assert len(model.requests) <= 9
    assert outcome.report is not None and "budget" in {e.code for e in outcome.errors}


async def test_the_whole_run_through_the_real_model_client(backends):
    """Only the network is replaced: JSON mode, schemas in the prompt, parsing and usage are the real code."""
    script, sent = Script(), []
    prompts = {name: load_prompt(name).text.split("\n---USER---\n")[0] for name in prompt_hashes()}

    def deepseek(http_request):
        body = json.loads(http_request.content)
        sent.append(body)
        system, user = (m["content"] for m in body["messages"][:2])
        name = next(n for n, text in prompts.items() if system.startswith(text))
        answer = script._answer(ChatRequest(AgentRole.SYSTEM, name, "", system, user))
        choice = {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": json.dumps(answer)}}
        usage = {"prompt_tokens": 1000, "completion_tokens": 100, "total_tokens": 1100}
        reply = {"id": "1", "object": "chat.completion", "created": 1, "model": "flash-1214", "choices": [choice]}
        return Response(200, json={**reply, "usage": usage})

    http = AsyncClient(transport=MockTransport(deepseek))
    client = openai.AsyncOpenAI(base_url="http://test/v1", api_key="k", http_client=http)
    prices = PriceTable.load(PROJECT_ROOT / "configs" / "pricing.yaml")
    model = OpenAICompatibleModel(ModelEndpoint(api_key="k"), prices, client)
    outcome = await system(model, backends).start(QUESTION, CONFIGS["E6"], "r1")
    assert outcome.errors == [] and outcome.report.status == "answered"
    assert [u.role for u in outcome.usage] == ["planner", "evidence", "synthesis", "verification"]
    assert all(u.cost_usd and u.served_model == "flash-1214" for u in outcome.usage)
    assert all(
        b["response_format"] == {"type": "json_object"} and "JSON Schema" in b["messages"][0]["content"] for b in sent
    )
