"""E5 and E6 continue from one draft, so that only the verification differs between them."""

from __future__ import annotations

import asyncio

import pytest
from fakes import Script, handle_of, make_backends
from test_cross_check import CONFIGS, QUESTION, claim, config, runner, sub

from mari.agents.service import DraftFailed, RunFailed
from mari.contracts.agents import SharedDraft
from mari.contracts.mcp_tools import ToolErrorCode
from mari.mcp_server.server import tool_error
from mari.providers.llm import LLMError

PAIR = [CONFIGS["E5"], CONFIGS["E6"]]


@pytest.fixture
def backends(tmp_path):
    return make_backends(tmp_path)


def right_and_wrong(request):
    source = handle_of(request, "0.81")
    texts = ("AlphaCXR reached an F1 score of 0.81 on CheXpert.", "AlphaCXR reached an F1 score of 0.93 on CheXpert.")
    return {"claims": [claim(n, text, source) for n, text in enumerate(texts, start=1)]}


def script(**more) -> Script:
    plan = {"sub_questions": [sub(QUESTION, "figure", "graph", entity_names=["CheXpert"])]}
    return Script(planner=plan, synthesis=right_and_wrong, revision={"changes": []}, **more)


async def test_both_conditions_continue_from_the_stored_draft_after_a_restart(backends):
    writer = script()
    shared = await runner(writer, backends).draft(QUESTION, PAIR, "d1")
    assert not {"verification", "revision"} & {r.prompt_name for r in writer.requests}
    stored = shared.model_dump_json()

    # A new program with nothing but the stored draft.
    restored, later = SharedDraft.model_validate_json(stored), script()
    again = runner(later, backends)
    five, found_five = await again.finish(restored, CONFIGS["E5"], "a1")
    assert later.requests == [], "E5 is the draft as it is"
    six, found_six = await again.finish(restored, CONFIGS["E6"], "a2")
    assert {r.prompt_name for r in later.requests} == {"verification", "revision"}
    assert restored.model_dump_json() == stored, "the shared draft is not changed"

    assert found_five == found_six and found_five.chunk_ids and found_five.element_ids
    assert five.first_draft == six.first_draft == shared.draft
    assert five.evidence_shown == six.evidence_shown and five.evidence_shown
    assert five.shared_draft_id == six.shared_draft_id == "d1"
    assert five.plan == six.plan == shared.plan
    assert (len(five.report.claims), len(six.report.claims), six.report.left_out) == (2, 1, 1)
    assert five.verification is None and five.first_verification is None
    assert [v.label for v in six.first_verification.verdicts] == ["supported", "unsupported"]

    calls = [u.call_id for u in shared.usage]
    assert [u.call_id for u in five.usage] == calls
    assert [u.call_id for u in six.usage][: len(calls)] == calls and len(six.usage) == len(calls) + len(later.requests)
    assert five.tool_calls == shared.tool_calls and len(six.tool_calls) > len(five.tool_calls)
    assert min(five.totals.latency_ms, six.totals.latency_ms) >= shared.latency_ms
    assert five.manifest.index_version == six.manifest.index_version == "words-1"
    assert (six.manifest.experiment_id, six.manifest.visual_index_version) == ("E6", "captions-1")


async def test_a_shared_draft_gives_the_same_answer_as_one_run(backends):
    shared = await runner(script(), backends).draft(QUESTION, PAIR, "d1")
    for setup in PAIR:
        parts, found_parts = await runner(script(), backends).finish(shared, setup, "a")
        whole, found_whole = await runner(script(), backends).answer(QUESTION, setup, "b")
        assert (parts.report, found_parts) == (whole.report, found_whole)
        assert parts.evidence_shown == whole.evidence_shown
        assert parts.totals.llm_calls == whole.totals.llm_calls
        assert parts.totals.tool_calls == whole.totals.tool_calls


async def test_an_abstention_is_shared_too(backends):
    model = Script(synthesis={"abstain": True, "not_answered": "The papers give no price."})
    shared = await runner(model, backends).draft(QUESTION, PAIR, "d1")
    for setup in PAIR:
        run, _ = await runner(Script(), backends).finish(shared, setup, "a")
        assert (run.report.status, run.report.abstention_reason) == ("abstained", "The papers give no price.")


async def test_limits_count_the_draft(backends):
    limited = [config(name, max_llm_calls=4) for name in ("E5", "E6")]
    shared = await runner(script(), backends).draft(QUESTION, limited, "d1")
    run, _ = await runner(script(), backends).finish(shared, limited[1], "a")
    assert run.totals.llm_calls <= 4

    late = shared.model_copy(update={"latency_ms": limited[1].budget.run_timeout_s * 1000 + 1})
    run, _ = await runner(script(), backends).finish(late, limited[1], "a")
    assert run.status == "failed" and run.errors[-1].code == "run_timeout"


async def test_a_draft_that_cannot_be_written_keeps_what_it_cost(backends):
    failing = Script(synthesis=LLMError("invalid_output", "nonsense"))
    with pytest.raises(DraftFailed) as caught:
        await runner(failing, backends).draft(QUESTION, PAIR, "d1")
    error = caught.value
    assert error.code == "invalid_output" and error.usage and error.tool_calls and error.errors
    assert error.retrieved.chunk_ids and error.versions["index_version"] == "words-1"
    assert error.plan is not None and error.manifest.experiment_id == "E5" and error.latency_ms > 0


async def test_system_faults_are_raised_with_their_cost(backends):
    broke = Script(synthesis=LLMError("http_402", "no credit"))
    with pytest.raises(LLMError, match="no credit") as caught:
        await runner(broke, backends).draft(QUESTION, PAIR, "d1")
    assert [u.prompt_name for u in caught.value.usage] == ["planner", "evidence"]

    async def down(tool):
        if tool == "check_quote":
            raise tool_error(ToolErrorCode.UNAVAILABLE, "down")

    quick = [config(name, tool_retries=0) for name in ("E5", "E6")]
    shared = await runner(script(), backends).draft(QUESTION, quick, "d2")
    with pytest.raises(RunFailed, match="check_quote") as caught:
        await runner(script(), backends, before=down).finish(shared, quick[1], "a")
    assert len(caught.value.usage) > len(shared.usage)


async def test_only_equal_conditions_can_share(backends):
    with pytest.raises(ValueError, match="equal up to verification"):
        await runner(Script(), backends).draft(QUESTION, [CONFIGS["E4"], CONFIGS["E6"]], "d1")
    shared = await runner(Script(), backends).draft(QUESTION, PAIR, "d1")
    for other in (CONFIGS["E4"], config("E6", max_llm_calls=29)):
        with pytest.raises(ValueError, match="not written for"):
            await runner(Script(), backends).finish(shared, other, "a")


async def test_two_conditions_can_finish_at_the_same_time(backends):
    shared = await runner(script(), backends).draft(QUESTION, PAIR, "d1")
    agents = runner(script(), backends)
    five, six = await asyncio.gather(*(agents.finish(shared, c, c.experiment_id) for c in PAIR))
    assert (len(five[0].report.claims), len(six[0].report.claims)) == (2, 1)
