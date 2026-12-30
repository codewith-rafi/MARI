"""Running a campaign: order, interruptions, spending limit, model updates, and keeping stand-ins apart."""

from __future__ import annotations

import pytest
from eval_helpers import CONFIGS, Answers, make_questions, make_store, make_usage, version

from mari.contracts.api import RunStatus
from mari.contracts.base import utc_now
from mari.contracts.retrieval import RankedIds
from mari.contracts.trace import AgentRole, RunError, ToolCallRecord
from mari.evaluation.records import Campaign, CampaignError, CampaignStore, write_atomically
from mari.evaluation.runner import CampaignRunner, DraftFailed, FrozenSettings, pending
from mari.evaluation.standin import StandInAnswerer


async def _probe():
    return version("v1")


def _runner(store, answers, questions, probe=_probe, limit=None, **more):
    return CampaignRunner(store, answers, questions, probe, max_cost_usd=limit, **more)


class Fault(Exception):
    def __init__(self, code, usage=()):
        super().__init__("it broke")
        self.code, self.usage = code, list(usage)


async def test_all_conditions_answer_a_question_before_the_next_one(tmp_path):
    questions = make_questions()
    store, answers = make_store(tmp_path, questions), Answers(questions)
    outcome = await _runner(store, answers, questions).run()
    assert (outcome.completed, outcome.stopped) == (15, None)
    texts = [text for text, _ in answers.asked]
    assert all(len(set(texts[i : i + 3])) == 1 for i in range(0, 15, 3))
    orders = {tuple(e for _, e in answers.asked[i : i + 3]) for i in range(0, 15, 3)}
    assert len(orders) > 1
    assert len(store.answers()) == 15


async def test_a_run_continues_after_an_interruption_without_asking_again(tmp_path):
    questions = make_questions()
    store = make_store(tmp_path, questions)

    def fail_at_seventh(run, count):
        if count == 7:
            raise Fault("tools_unavailable", [make_usage(0.5)])

    first = Answers(questions, fail_at_seventh)
    outcome = await _runner(store, first, questions).run()
    assert outcome.completed == 6
    assert "tools_unavailable" in outcome.stopped
    assert store.interruptions()[0].usage[0].cost_usd == 0.5
    second = Answers(questions)
    assert (await _runner(store, second, questions).run()).completed == 9
    assert first.asked == [*first.asked[:6], second.asked[0]]
    assert not set(first.asked[:6]) & set(second.asked)
    assert (await _runner(store, Answers(questions), questions).run()).completed == 0


async def test_a_program_error_is_not_scored_as_a_wrong_answer(tmp_path):
    questions = make_questions()
    store = make_store(tmp_path, questions)

    def bug(run, count):
        raise KeyError("oops")

    outcome = await _runner(store, Answers(questions, bug), questions).run()
    assert "KeyError" in outcome.stopped
    assert store.answers() == {}


def _failed(run, code, recovered=False):
    error = RunError(node="n", code=code, message="no luck", recovered=recovered, at=utc_now())
    return run.model_copy(update={"status": RunStatus.FAILED, "report": None, "errors": [error]})


async def test_a_failed_run_is_a_result_but_four_in_a_row_stop_the_campaign(tmp_path):
    questions = make_questions()
    store = make_store(tmp_path / "one", questions)
    one_failure = Answers(questions, lambda run, count: _failed(run, "bad") if count == 2 else None)
    outcome = await _runner(store, one_failure, questions).run()
    assert outcome.stopped is None
    assert sum(a.status is RunStatus.FAILED for a in store.answers().values()) == 1
    store = make_store(tmp_path / "many", questions)
    outcome = await _runner(store, Answers(questions, lambda r, n: _failed(r, "bad")), questions).run()
    assert outcome.completed == 4
    assert "no luck" in outcome.stopped


async def test_a_fault_reported_inside_a_run_pauses_too(tmp_path):
    questions = make_questions()
    store = make_store(tmp_path, questions)
    outcome = await _runner(store, Answers(questions, lambda r, n: _failed(r, "http_402")), questions).run()
    assert "http_402" in outcome.stopped
    assert store.answers() == {}


async def test_the_spending_limit_counts_earlier_and_wasted_money(tmp_path):
    questions = make_questions()
    store = make_store(tmp_path, questions)

    def cost(run, count):
        if count == 3:
            raise Fault("unavailable", [make_usage(0.25)])
        return run.model_copy(update={"usage": [make_usage(0.25)]})

    await _runner(store, Answers(questions, cost), questions).run()
    outcome = await _runner(
        store, Answers(questions, lambda r, n: r.model_copy(update={"usage": [make_usage(0.25)]})), questions, limit=1.0
    ).run()
    assert outcome.completed == 1  # 0.50 for two answers, 0.25 lost, 0.25 for this one
    assert "$1.00" in outcome.stopped


async def test_an_unknown_price_stops_a_limited_run(tmp_path):
    questions = make_questions()
    store = make_store(tmp_path, questions)
    unknown = Answers(questions, lambda r, n: r.model_copy(update={"usage": [make_usage(None)]}))
    outcome = await _runner(store, unknown, questions, limit=5).run()
    assert outcome.completed == 1
    assert "unknown" in outcome.stopped


async def test_answers_of_an_older_model_version_can_be_repeated(tmp_path):
    questions = make_questions()
    store = make_store(tmp_path, questions)
    names = iter(["v1", "v1", "v2", "v2", "v2"])

    async def probe():
        return version(next(names, "v2"))

    outcome = await _runner(store, Answers(questions), questions, probe, check_version_every=1).run()
    assert outcome.versions == {"v1", "v2"}
    old = [a for a in store.answers().values() if a.model_version.name == "v1"]
    assert len(old) == 6
    outcome = await _runner(store, Answers(questions), questions, probe).run(repeat_outdated=True)
    assert outcome.completed == 6
    assert {a.model_version.name for a in store.answers().values()} == {"v2"}
    assert len(store.replaced_answers()) == 6


async def test_changed_settings_stop_the_campaign(tmp_path):
    questions = make_questions()
    store = make_store(tmp_path, questions)

    def new_index(run, count):
        if count < 4:
            return run
        return run.model_copy(update={"manifest": run.manifest.model_copy(update={"index_version": "other"})})

    outcome = await _runner(store, Answers(questions, new_index), questions).run()
    assert outcome.completed == 3
    assert "index_version" in outcome.stopped


def test_a_part_that_is_not_used_is_not_a_change():
    manifest = StandInAnswerer._manifest(CONFIGS["E1"])
    unused = manifest.model_copy(update={"index_version": "none", "vlm": None})
    frozen = FrozenSettings([unused])
    assert frozen.changed(manifest) == []
    frozen.add(manifest)
    assert frozen.changed(unused) == []
    assert frozen.changed(manifest.model_copy(update={"index_version": "b"})) == ["index_version"]


async def test_stand_ins_and_real_answers_cannot_mix(tmp_path):
    questions = make_questions()
    real, invented = make_store(tmp_path, questions, stand_in=False), make_store(tmp_path, questions)
    with pytest.raises(CampaignError):
        _runner(real, Answers(questions), questions)
    with pytest.raises(CampaignError):
        _runner(invented, Answers(questions, stand_in=False), questions)
    # An answerer that calls itself real but used a stand-in model is caught by its manifest.
    outcome = await _runner(real, Answers(questions, stand_in=False), questions).run()
    assert "stand-in" in outcome.stopped
    assert real.answers() == {}
    with pytest.raises(CampaignError):
        CampaignStore(tmp_path / "x").create(invented.campaign().model_copy(update={"campaign_id": "test-1"}))


async def test_corrected_questions_are_asked_again(tmp_path):
    questions = make_questions()
    store = make_store(tmp_path, questions)
    await _runner(store, Answers(questions), questions).run()
    questions[0] = questions[0].model_copy(update={"question": "What accuracy did model 1 reach on the test set?"})
    questions[1] = questions[1].model_copy(update={"rubric": ["Corrected"]})  # the answer stays valid
    left = pending(store.campaign(), questions, store.answers())
    assert [(q.question_id, len(tasks)) for q, tasks in left] == [(questions[0].question_id, 3)]


def test_two_windows_cannot_run_one_campaign(tmp_path):
    store = make_store(tmp_path, make_questions())
    with store.lock(), pytest.raises(CampaignError, match="another window"), CampaignStore(store.directory).lock():
        pass
    with store.lock():
        pass


def test_a_crash_while_writing_leaves_the_old_file(tmp_path, monkeypatch):
    path = tmp_path / "a.json"
    write_atomically(path, "old")

    def crash(*_):
        raise KeyboardInterrupt

    monkeypatch.setattr("mari.evaluation.records.os.replace", crash)
    with pytest.raises(KeyboardInterrupt):
        write_atomically(path, "new")
    assert path.read_text() == "old"


async def test_several_questions_at_once_give_the_same_set_of_answers(tmp_path):
    questions = make_questions()
    store = make_store(tmp_path, questions)
    several: Campaign = store.campaign().model_copy(update={"parallel": 3})
    store.create(several)
    outcome = await _runner(store, Answers(questions), questions).run()
    assert outcome.completed == len(store.answers()) == 15


# --- One draft for E5 and E6 ---

SHARED = ("E4", "E5", "E6")


def _paid(store):
    return sorted(u.call_id for u in store.usage())


async def test_two_conditions_share_a_draft_that_is_paid_once(tmp_path):
    questions = make_questions(texts=6)
    store, answers = make_store(tmp_path, questions, SHARED), Answers(questions, lambda r, n: _cost(r))
    outcome = await _runner(store, answers, questions, limit=1000).run()
    assert outcome.stopped is None
    found = store.answers()
    for question in questions:
        e5, e6 = (found[e, question.question_id].result for e in ("E5", "E6"))
        assert e5.shared_draft_id == e6.shared_draft_id
        if e5.report is None:
            assert e6.report is None  # without a draft both have failed
            continue
        assert e5.report.claims == e6.first_draft.claims
        assert {u.call_id for u in e5.usage} < {u.call_id for u in e6.usage}
        assert e5.first_verification is None and e6.first_verification is not None
    each_answer = [u.call_id for a in found.values() for u in a.result.usage]
    assert len(each_answer) > len(set(each_answer)) == len(_paid(store))
    assert sum(name == "draft" for _, name in answers.asked) == len(questions)
    i = answers.asked.index((questions[0].question, "draft"))
    assert [name for _, name in answers.asked[i : i + 3]] == ["draft", "E5", "E6"]


def _cost(run):
    return run.model_copy(update={"usage": [u.model_copy(update={"cost_usd": 0.25}) for u in run.usage]})


@pytest.mark.parametrize("stopped_at", ["E5", "E6"])
async def test_a_stop_after_the_draft_continues_from_it(tmp_path, stopped_at):
    questions = make_questions(texts=1, unanswerable=0)
    store = make_store(tmp_path, questions, ("E5", "E6"))

    def stop(run, count):
        if run.experiment_id == stopped_at:
            raise Fault("unavailable", [make_usage()])

    first = Answers(questions, stop)
    assert "unavailable" in (await _runner(store, first, questions).run()).stopped
    assert ("E5", questions[0].question_id) in store.answers() or stopped_at == "E5"
    before = store.drafts()[questions[0].question_id].shared
    second = Answers(questions)
    assert (await _runner(store, second, questions).run()).stopped is None
    assert "draft" not in [name for _, name in second.asked]
    assert [name for _, name in second.asked] == (["E5", "E6"] if stopped_at == "E5" else ["E6"])
    found = store.answers()
    assert {a.result.shared_draft_id for a in found.values()} == {before.draft_id}
    assert {u.call_id for u in before.usage} <= set(_paid(store))
    assert (await _runner(store, Answers(questions), questions).run()).completed == 0


async def test_the_spending_limit_holds_between_the_draft_and_its_check(tmp_path):
    questions = make_questions(texts=1, unanswerable=0)
    store = make_store(tmp_path, questions, ("E5", "E6"))
    outcome = await _runner(store, Answers(questions), questions, limit=0.0001).run()
    assert outcome.stopped is None  # stand-ins cost nothing

    class Dear(Answers):
        async def draft(self, *arguments):
            shared = await super().draft(*arguments)
            return shared.model_copy(update={"usage": [make_usage(2.0)]})

    store = make_store(tmp_path / "dear", questions, ("E5", "E6"))
    outcome = await _runner(store, Dear(questions), questions, limit=1.0).run()
    assert "$1.00" in outcome.stopped
    assert [e for e, _ in store.answers()] == ["E5"]  # handing in the draft costs nothing more
    outcome = await _runner(store, Answers(questions), questions, limit=3.0).run()
    assert (outcome.completed, outcome.stopped) == (1, None)


async def test_a_repeat_and_a_new_model_version_redo_both(tmp_path):
    questions = make_questions(texts=1, unanswerable=0)
    store = make_store(tmp_path, questions, ("E5", "E6"))
    await _runner(store, Answers(questions), questions).run()

    async def newer():
        return version("v2")

    again = Answers(questions)
    assert (await _runner(store, again, questions, newer).run(repeat_outdated=True)).completed == 2
    assert [name for _, name in again.asked] == ["draft", "E5", "E6"]
    assert len(store._read_drafts("*.json.old")) == 1  # the first draft stays on record, with its cost
    # Stopped before E6, and the model is updated before the next start: a check by newer weights would not be fair.
    store.answer_path("E6", questions[0].question_id).unlink()

    async def newest():
        return version("v3")

    again = Answers(questions)
    await _runner(store, again, questions, newest).run()
    assert [name for _, name in again.asked] == ["draft", "E5", "E6"]
    assert {a.model_version.name for a in store.answers().values()} == {"v3"}


async def test_a_failed_check_leaves_the_unchecked_answer_valid(tmp_path):
    questions = make_questions(texts=1, unanswerable=0)
    store = make_store(tmp_path, questions, ("E5", "E6"))
    broken = Answers(questions, lambda r, n: _failed(r, "bad_output") if r.experiment_id == "E6" else None)
    assert (await _runner(store, broken, questions).run()).stopped is None
    status = {e: a.status for (e, _), a in store.answers().items()}
    assert status == {"E5": RunStatus.COMPLETED, "E6": RunStatus.FAILED}


async def test_without_a_draft_both_conditions_have_failed(tmp_path):
    questions = make_questions(texts=1, unanswerable=0)
    store = make_store(tmp_path, questions, ("E5", "E6"))
    answers = Answers(questions)
    good, _ = await answers.answer(questions[0].question, CONFIGS["E5"], "x")

    class NoDraft(Answers):
        async def draft(self, question, configs, run_id):
            runs = {}
            for c in configs:
                manifest = StandInAnswerer._manifest(c)
                changes = {"experiment_id": c.experiment_id, "manifest": manifest, "shared_draft_id": run_id}
                runs[c.experiment_id] = (_failed(good.model_copy(update=changes), "bad_output"), RankedIds())
            raise DraftFailed(runs)

    outcome = await _runner(store, NoDraft(questions), questions).run()
    assert (outcome.completed, outcome.stopped) == (2, None)
    assert {a.status for a in store.answers().values()} == {RunStatus.FAILED}
    assert pending(store.campaign(), questions, store.answers(), store.drafts(), version="v1") == []


async def test_a_fault_while_drafting_pauses_and_counts_its_cost(tmp_path):
    questions = make_questions(texts=1, unanswerable=0)
    store = make_store(tmp_path, questions, ("E5", "E6"))

    def broken(count):
        raise Fault("tools_unavailable", [make_usage(0.5)])

    outcome = await _runner(store, Answers(questions, on_draft=broken), questions).run()
    assert "tools_unavailable" in outcome.stopped
    assert store.answers() == {} and len(store.usage()) == 1


def test_new_run_settings_are_frozen_one_by_one():
    manifest = StandInAnswerer._manifest(CONFIGS["E5"]).model_copy(
        update={"visual_index_version": "a", "chunking": "1", "model_settings": {"llm.temperature": "0"}}
    )
    frozen = FrozenSettings([manifest])
    without_images = manifest.model_copy(update={"visual_index_version": None})
    assert frozen.changed(without_images) == []
    for changes in ({"visual_index_version": "b"}, {"chunking": "2"}, {"code_version": "other"}):
        assert frozen.changed(manifest.model_copy(update=changes)) == list(changes)
    warmer = manifest.model_copy(update={"model_settings": {"llm.temperature": "0.7", "vlm.temperature": "0"}})
    assert frozen.changed(warmer) == ["model_settings: llm.temperature"]


@pytest.mark.parametrize("repaired_after", [3, None])
async def test_a_part_that_never_works_stops_the_campaign(tmp_path, repaired_after):
    questions = make_questions()
    store = make_store(tmp_path, questions)

    def without_graph(run, count):
        ok = repaired_after is not None and count > repaired_after
        call = ToolCallRecord(
            call_id=str(count), role=AgentRole.EVIDENCE, tool="query_graph", arguments={}, ok=ok,
            error_code=None if ok else "INTERNAL", latency_ms=1, started_at=utc_now(),
        )  # fmt: skip
        return run.model_copy(update={"tool_calls": [call]})

    outcome = await _runner(store, Answers(questions, without_graph), questions).run()
    if repaired_after is None:
        assert outcome.completed == 4 and "query_graph did not work in 4 runs" in outcome.stopped
    else:
        assert outcome.stopped is None
