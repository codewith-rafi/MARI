"""Background runs: events, review, cancelling, failures and restarts."""

from __future__ import annotations

import asyncio
from functools import partial

import pytest
from fakes import FakeReader, Script, handle_of, make_backends
from fastapi.testclient import TestClient as _TestClient
from langgraph.checkpoint.memory import InMemorySaver

from mari.agents.context import RunFailed
from mari.agents.service import LangGraphRunService, QuestionRunner
from mari.agents.system import AgentSystem, manifest_builder
from mari.api.app import create_app
from mari.config import PROJECT_ROOT, Settings
from mari.contracts.agents import HumanReview
from mari.contracts.api import CreateRunRequest
from mari.contracts.experiment import load_experiments
from mari.interfaces import ReviewConflict
from mari.mcp_server.server import create_server
from mari.providers.llm import LLMError
from mari.runtime import checkpoint_serializer

#: The API answers only to this computer's own names.
TestClient = partial(_TestClient, base_url="http://localhost")
CONFIGS = load_experiments(PROJECT_ROOT / "configs" / "experiments")
QUESTION = "Which F1 score did AlphaCXR reach on CheXpert?"


class World:
    """Everything that survives a restart, plus a way to start the service again."""

    def __init__(self, tmp_path) -> None:
        self.settings = Settings(_env_file=None, data_dir=tmp_path)
        self.backends = make_backends(tmp_path)
        self.repository = self.backends.repository
        self.saver = InMemorySaver(serde=checkpoint_serializer())
        self.before = None

    def system(self, model) -> AgentSystem:
        async def before(tool):
            if self.before is not None:
                await self.before(tool)

        tools = create_server(self.backends, before)
        return AgentSystem(llm=model, tools=tools, visuals=FakeReader(), checkpointer=self.saver)

    def service(self, model=None) -> LangGraphRunService:
        manifest = manifest_builder(self.settings, self.repository)
        return LangGraphRunService(self.repository, self.system(model or Script()), CONFIGS, manifest)


@pytest.fixture
def world(tmp_path):
    return World(tmp_path)


async def collect(service, run_id, after=0, until=None):
    events = []
    async with asyncio.timeout(20):
        async for event in service.events(run_id, after):
            events.append(event)
            if until and event.type == "status" and event.status == until:
                break
    return events


def request(**more) -> CreateRunRequest:
    return CreateRunRequest(question=QUESTION, **more)


async def test_a_run_is_streamed_and_stored(world):
    service = world.service()
    run = await service.create(request())
    assert run.status == "queued"
    events = await collect(service, run.run_id)

    assert [e.seq for e in events] == list(range(1, len(events) + 1))
    assert [e.status for e in events if e.type == "status"] == ["queued", "running", "completed"]
    kinds = [e.type for e in events]
    assert kinds.index("plan") < kinds.index("tool", kinds.index("plan")) < kinds.index("report")
    steps = {(e.node, e.state) for e in events if e.type == "step"}
    assert {("planner", "finished"), ("evidence", "started"), ("verification", "finished")} <= steps

    done = await service.get(run.run_id)
    assert done.status == "completed" and done.report.status == "answered" and done.plan is not None
    assert done.totals.llm_calls == len(done.usage) == 4 and done.totals.tool_calls == len(done.tool_calls)
    assert done.totals.latency_ms > 0 and done.totals.cost_usd is None, "an unknown price is not zero"
    assert done.manifest.index_version == "words-1" and done.manifest.corpus_version.startswith("2-papers")
    assert set(done.manifest.prompt_hashes) >= {"planner", "synthesis", "verification"}
    evidence_id = done.report.evidence[0].evidence_id
    assert evidence_id in world.repository.evidence([evidence_id])
    assert [e.seq for e in await collect(service, run.run_id, after=5)] == list(range(6, len(events) + 1))
    async with asyncio.timeout(10):  # finished runs are cleaned up, just after the final status is announced
        while await world.system(Script()).has_checkpoint(run.run_id):
            await asyncio.sleep(0.05)


async def test_a_failed_run_says_why_and_keeps_its_cost(world):
    service = world.service(Script(synthesis=LLMError("http_400", "bad request")))
    run = await service.create(request(experiment_id="E1"))
    await collect(service, run.run_id)
    failed = await service.get(run.run_id)
    assert failed.status == "failed" and failed.report is None
    assert failed.errors[-1].code == "http_400" and failed.usage and failed.plan


async def test_review_pauses_the_run_and_the_draft_can_be_read(world):
    model = Script()
    service = world.service(model)
    run = await service.create(request(require_review=True))
    await collect(service, run.run_id, until="awaiting_review")
    waiting = await service.get(run.run_id)
    assert waiting.status == "awaiting_review" and waiting.report.claims

    await service.review(run.run_id, HumanReview(action="approve"))
    events = await collect(service, run.run_id)
    assert [e.seq for e in events] == list(range(1, len(events) + 1))
    done = await service.get(run.run_id)
    assert done.status == "completed" and len(done.usage) == len(model.requests)


async def test_a_waiting_run_survives_a_restart(world):
    first = world.service()
    run = await first.create(request(require_review=True))
    await collect(first, run.run_id, until="awaiting_review")
    await first.close()

    second = world.service()
    await second.recover()
    await second.review(run.run_id, HumanReview(action="reject", comment="no"))
    await collect(second, run.run_id)
    done = await second.get(run.run_id)
    assert done.status == "cancelled", "a rejected answer must not look like an approved one"
    assert (done.errors[-1].code, done.errors[-1].message) == ("rejected", "no")


async def test_an_interrupted_run_continues_from_its_checkpoint(world):
    reached = asyncio.Event()

    async def hang(tool):
        if tool == "check_quote":
            reached.set()
            await asyncio.sleep(30)

    world.before = hang
    first = world.service()
    run = await first.create(request())
    async with asyncio.timeout(10):
        await reached.wait()
    await first.close()
    assert (await first.get(run.run_id)).status == "running", "stopping the program is not cancelling"

    world.before = None
    again = Script()
    second = world.service(again)
    await second.recover()
    await collect(second, run.run_id)
    done = await second.get(run.run_id)
    assert done.status == "completed"
    assert {r.prompt_name for r in again.requests} == {"verification"}, "finished steps are not repeated"
    assert {u.prompt_name for u in done.usage} >= {"planner", "synthesis"}, "earlier cost is kept"


async def test_a_run_without_a_checkpoint_is_closed_after_a_restart(world):
    first = world.service()
    run = await first.create(request(require_review=True))
    await collect(first, run.run_id, until="awaiting_review")
    world.saver = InMemorySaver(serde=checkpoint_serializer())  # what happens with SQLite
    second = world.service()
    await second.recover()
    closed = await second.get(run.run_id)
    assert (closed.status, closed.errors[-1].code) == ("failed", "interrupted")


async def test_cancelling_stops_running_waiting_and_queued_runs(world):
    started = asyncio.Event()

    async def slow(tool):
        started.set()
        await asyncio.sleep(30)

    world.before = slow
    service = world.service()
    running = await service.create(request())
    queued = await service.create(request())
    async with asyncio.timeout(10):
        await started.wait()
    assert (await service.get(queued.run_id)).status == "queued", "one question at a time"
    async with asyncio.timeout(5):
        assert (await service.cancel(queued.run_id)).status == "cancelled"
        assert (await service.cancel(running.run_id)).status == "cancelled"
        assert (await collect(service, running.run_id))[-1].status == "cancelled"

    world.before = None
    waiting = await service.create(request(require_review=True))
    await collect(service, waiting.run_id, until="awaiting_review")
    assert (await service.cancel(waiting.run_id)).status == "cancelled"
    assert (await service.review(waiting.run_id, HumanReview(action="approve"))).status == "cancelled"


async def test_the_experiment_entry_point(world):
    manifest = manifest_builder(world.settings, world.repository)
    runner = QuestionRunner(world.system(Script()), manifest)
    run, ranked = await runner.answer(QUESTION, CONFIGS["E6"], "q1")
    assert run.status == "completed" and run.manifest.experiment_id == "E6"
    assert ranked.chunk_ids[0] == "PMC1-c0001"

    failing = QuestionRunner(world.system(Script(synthesis=LLMError("truncated", "too long"))), manifest)
    run, ranked = await failing.answer(QUESTION, CONFIGS["E1"], "q2")
    assert run.status == "failed" and run.usage and run.manifest and ranked.chunk_ids and run.plan

    broke = QuestionRunner(world.system(Script(planner=LLMError("http_402", "no credit"))), manifest)
    with pytest.raises(LLMError, match="no credit"):
        await broke.answer(QUESTION, CONFIGS["E1"], "q3")


async def test_a_review_names_the_draft_it_is_about(world):
    def add(request):
        text = "AlphaCXR was tested on frontal views only."
        return {
            "new_claims": [{"number": 1, "kind": "fact", "text": text, "evidence": [handle_of(request, "frontal")]}]
        }

    service = world.service(Script(revision=add))
    run = await service.create(request(require_review=True))
    await collect(service, run.run_id, until="awaiting_review")
    first = await service.get(run.run_id)
    assert first.draft_version == 1

    seen = first.draft_version
    await service.review(run.run_id, HumanReview(action="revise", comment="Add the limitation", draft_version=seen))
    after = len(await asyncio.to_thread(world.repository.events, run.run_id, 0))
    await collect(service, run.run_id, after=after, until="awaiting_review")
    second = await service.get(run.run_id)
    assert second.draft_version == 2 and len(second.report.claims) == 2
    assert second.first_draft == first.first_draft

    with pytest.raises(ReviewConflict) as caught:
        await service.review(run.run_id, HumanReview(action="approve", draft_version=seen))
    assert caught.value.code == "old_draft"
    assert (await service.get(run.run_id)).status == "awaiting_review", "nothing happened to the new draft"
    with TestClient(create_app(world.settings, world.repository, runs=service)) as client:
        reply = client.post(f"/api/runs/{run.run_id}/review", json={"action": "approve", "draft_version": seen})
    assert reply.status_code == 409 and reply.json()["code"] == "old_draft"


async def test_of_two_reviews_at_once_one_is_refused(world):
    service = world.service()
    run = await service.create(request(require_review=True))
    await collect(service, run.run_id, until="awaiting_review")
    answers = [HumanReview(action="approve"), HumanReview(action="reject", comment="wrong")]
    results = await asyncio.gather(*(service.review(run.run_id, a) for a in answers), return_exceptions=True)
    assert [type(r) for r in results].count(ReviewConflict) == 1
    await collect(service, run.run_id)
    assert (await service.get(run.run_id)).status == "completed"


async def test_a_review_and_a_restart_keep_the_versions_and_the_time(world):
    first = world.service()
    run = await first.create(request(require_review=True))
    await collect(first, run.run_id, until="awaiting_review")
    before = await first.get(run.run_id)
    await first.close()
    second = world.service()
    await second.recover()
    await second.review(run.run_id, HumanReview(action="approve"))
    await collect(second, run.run_id)
    done = await second.get(run.run_id)
    assert done.manifest.index_version == before.manifest.index_version == "words-1"
    assert done.answer_status == "answered" and done.verification and done.evidence_shown
    assert (await second.list(5, 0)).runs[0].answer_status == "answered"


async def test_a_cancelled_run_keeps_its_time(world):
    started = asyncio.Event()

    async def slow(tool):
        started.set()
        await asyncio.sleep(30)

    world.before = slow
    service = world.service()
    run = await service.create(request())
    async with asyncio.timeout(10):
        await started.wait()
    await asyncio.sleep(0.2)
    assert (await service.cancel(run.run_id)).totals.latency_ms >= 200


async def test_an_experiment_stops_when_the_graph_is_down(world):
    """Otherwise E4 would silently be measured as a second E3."""
    world.backends.graph = None
    plan = {"sub_questions": [{"text": QUESTION, "needs": ["graph"], "entity_names": ["CheXpert"]}]}
    runner = QuestionRunner(world.system(Script(planner=plan)), manifest_builder(world.settings, world.repository))
    with pytest.raises(RunFailed, match="resolve_entity"):
        await runner.answer(QUESTION, CONFIGS["E4"], "q1")


def test_the_http_api_runs_a_question(world):
    """Through the real application, including the event stream."""
    from contextlib import asynccontextmanager

    service = world.service()
    app = create_app(world.settings, world.repository, runs=service)

    @asynccontextmanager
    async def lifespan(_app):
        yield
        await service.close()

    app.router.lifespan_context = lifespan
    with TestClient(app) as client:
        run = client.post("/api/runs", json={"question": QUESTION, "require_review": True}).json()
        with client.stream("GET", f"/api/runs/{run['run_id']}/events") as stream:
            for line in stream.iter_lines():
                if "awaiting_review" in line:
                    client.post(f"/api/runs/{run['run_id']}/review", json={"action": "approve"}).raise_for_status()
        done = client.get(f"/api/runs/{run['run_id']}").json()
        assert done["status"] == "completed" and done["report"]["claims"]
        assert client.post(f"/api/runs/{run['run_id']}/review", json={"action": "approve"}).status_code == 409
