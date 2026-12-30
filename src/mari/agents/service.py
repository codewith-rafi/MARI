"""``RunService``: runs questions in the background for the HTTP API, stores them, and streams their events."""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from contextlib import asynccontextmanager, suppress
from functools import partial
from typing import Any

from pydantic import TypeAdapter
from sqlalchemy import make_url

from ..config import Settings
from ..contracts.agents import HumanReview, ResearchPlan, SharedDraft
from ..contracts.api import (
    CreateRunRequest,
    ErrorEvent,
    PlanEvent,
    ReportEvent,
    RunDetail,
    RunEvent,
    RunList,
    RunStatus,
    RunTotals,
    StatusEvent,
    StepEvent,
    ToolEvent,
)
from ..contracts.base import utc_now
from ..contracts.experiment import ExperimentConfig, load_experiments
from ..contracts.mcp_tools import ToolErrorCode
from ..contracts.retrieval import RankedIds
from ..contracts.trace import AgentRole, RunError, RunManifest, ToolCallRecord
from ..db.repository import Repository
from ..interfaces import ReviewConflict
from ..providers.llm import ChatModel
from ..runtime import checkpoint_serializer
from ..tracing import send_trace
from .context import FATAL_LLM_CODES, Meter, RunFailed, StepState, VisualReader
from .system import AgentSystem, ManifestBuilder, Outcome, manifest_builder

_EVENT: TypeAdapter[RunEvent] = TypeAdapter(RunEvent)


class _Live:
    """Events of one run: numbered, stored, and announced to everyone who is listening."""

    def __init__(self, repository: Repository, run_id: str, last_seq: int) -> None:
        self._repository = repository
        self._run_id = run_id
        self._seq = last_seq
        self._lock = asyncio.Lock()
        self.changed = asyncio.Condition()

    async def emit(self, kind: type[Any], **values: Any) -> None:
        async with self._lock:
            self._seq += 1
            event = kind(seq=self._seq, run_id=self._run_id, at=utc_now(), **values)
            await asyncio.to_thread(self._repository.append_event, event)
        async with self.changed:
            self.changed.notify_all()

    async def step(
        self, role: AgentRole, node: str, state: StepState, sub_question_id: str | None, message: str
    ) -> None:
        await self.emit(StepEvent, role=role, node=node, state=state, sub_question_id=sub_question_id, message=message)

    async def tool(self, call: ToolCallRecord) -> None:
        await self.emit(ToolEvent, call=call)

    async def error(self, error: RunError) -> None:
        await self.emit(ErrorEvent, error=error)


#: Faults that would hit every question, so an experiment has to stop instead of filling up with failures.
SYSTEM_FAULTS = FATAL_LLM_CODES | {"unavailable", "tools_unavailable", "retrieval_unavailable", "vision_unavailable"}
TOOL_CRASHED = "tool_crashed"
_DEAD_TOOL = (ToolErrorCode.UNAVAILABLE, ToolErrorCode.TIMEOUT)
#: The service refuses this picture. It would refuse it again, so pausing would block a campaign for good.
_REFUSED = {"http_400", "http_413", "http_415", "http_422"}


def _broken_tools(calls: Sequence[ToolCallRecord], codes: Sequence[ToolErrorCode] = _DEAD_TOOL) -> list[str]:
    """Tools that failed with one of ``codes`` and never answered."""
    down = {c.tool for c in calls if c.error_code in codes}
    return sorted(down - {c.tool for c in calls if c.ok})


def _vision_is_down(results: Sequence[str | None]) -> bool:
    """Every reading failed, at least one because the service itself did not work."""
    if not results or None in results:
        return False
    return any(
        code in {"timeout", "unavailable", "no_vision_model"} or (code.startswith("http_") and code not in _REFUSED)
        for code in results
        if code
    )


def _details(outcome: Outcome) -> dict[str, Any]:
    """What a run stores besides its report, so that the work of the verifier can be measured."""
    state = outcome.state
    return {
        "first_draft": state.get("first_draft"),
        "first_verification": state.get("first_verification"),
        "verification": outcome.verification,
        "evidence_shown": outcome.evidence_shown,
    }


class DraftFailed(RunFailed):
    """No shared draft was written. It is not a system fault, so every condition that waits for it has failed."""

    def __init__(self, error: Exception, outcome: Outcome, meter: Meter, manifest: RunManifest) -> None:
        super().__init__(getattr(error, "code", "internal"), str(error), list(meter.usage))
        self.tool_calls: list[ToolCallRecord] = list(meter.tool_calls)
        self.errors: list[RunError] = list(meter.errors)
        self.versions: dict[str, str] = dict(outcome.versions)
        self.latency_ms = outcome.latency_ms
        self.retrieved: RankedIds = outcome.retrieved
        self.plan: ResearchPlan | None = outcome.state.get("plan")
        self.manifest = manifest


class QuestionRunner:
    """Answers one question at a time for the experiments: nothing is stored, and no person is asked.

    Every method raises ``LLMError`` or ``RunFailed`` for a code in ``SYSTEM_FAULTS``, with everything that was spent in
    ``usage``. Such a fault says nothing about the question.
    """

    def __init__(self, system: AgentSystem, manifest: ManifestBuilder) -> None:
        self._system = system
        self._manifest = manifest

    async def answer(self, question: str, config: ExperimentConfig, run_id: str) -> tuple[RunDetail, RankedIds]:
        """Return the run, also when it failed, with what the searches found (see ``Outcome.retrieved``)."""
        created_at, meter = utc_now(), Meter(config.budget)
        outcome = await self._system.start(question, config, run_id, meter=meter)
        await self._check(outcome, meter, run_id)
        return await self._result(question, config, run_id, created_at, outcome, meter), outcome.retrieved

    async def draft(self, question: str, configs: Sequence[ExperimentConfig], run_id: str) -> SharedDraft:
        """Do the work that conditions have in common when they differ only in verification: E5 and E6.

        Raises ``DraftFailed`` when no draft could be written.
        """
        base = next((c for c in configs if not c.factors.verification), configs[0])
        if any(_before_checking(c) != _before_checking(base) for c in configs):
            raise ValueError("only conditions that are equal up to verification can share a draft")
        created_at, meter = utc_now(), Meter(base.budget)
        outcome = await self._system.start(question, base, run_id, draft_only=True, meter=meter)
        await self._check(outcome, meter, run_id)
        draft = outcome.state.get("draft")
        if outcome.failure is not None or draft is None:
            error = outcome.failure or RunFailed("internal", "the run ended without a draft")
            raise DraftFailed(error, outcome, meter, await self._build_manifest(base, outcome))
        return SharedDraft(
            draft_id=run_id,
            question=question,
            base_experiment_id=base.experiment_id,
            config_hashes={c.experiment_id: c.config_hash for c in configs},
            plan=outcome.state.get("plan"),
            findings=outcome.state.get("findings") or {},
            visual_findings=outcome.state.get("visual_findings") or {},
            draft=draft,
            usage=list(meter.usage),
            tool_calls=list(meter.tool_calls),
            errors=list(meter.errors),
            versions=outcome.versions,
            latency_ms=outcome.latency_ms,
            created_at=created_at,
        )

    async def finish(self, shared: SharedDraft, config: ExperimentConfig, run_id: str) -> tuple[RunDetail, RankedIds]:
        """Continue under one condition. Needs nothing but ``shared``, which it does not change.

        Usage, tool calls, errors and time include those of the draft, as if the run had been done in one go.
        """
        if shared.config_hashes.get(config.experiment_id) != config.config_hash:
            raise ValueError(f"this draft was not written for {config.experiment_id} with its current settings")
        meter = Meter(config.budget, shared.usage, shared.tool_calls, shared.errors, spent_s=shared.latency_ms / 1000)
        outcome = await self._system.finish(shared, config, run_id, meter=meter)
        await self._check(outcome, meter, run_id)
        outcome.latency_ms += shared.latency_ms
        run = await self._result(shared.question, config, run_id, shared.created_at, outcome, meter)
        return run.model_copy(update={"shared_draft_id": shared.draft_id}), outcome.retrieved

    async def _check(self, outcome: Outcome, meter: Meter, run_id: str) -> None:
        await self._system.forget(run_id)
        fault = outcome.failure if getattr(outcome.failure, "code", None) in SYSTEM_FAULTS else None
        # A person asking one question is served by an answer without the graph. An experiment is not: E4 without its
        # graph is E3 under another name.
        if fault is None and (broken := _broken_tools(meter.tool_calls)):
            fault = RunFailed("tools_unavailable", f"These tools never answered: {', '.join(broken)}.")
        if fault is None and _vision_is_down(meter.reading_results):
            codes = ", ".join(sorted({code for code in meter.reading_results if code}))
            fault = RunFailed("vision_unavailable", f"The vision model read none of the figures ({codes}).")
        if fault is not None:
            fault.usage = list(meter.usage)  # type: ignore[attr-defined]
            raise fault
        if crashed := _broken_tools(meter.tool_calls, [ToolErrorCode.INTERNAL]):
            # This request crashed them. The next question can work, so it counts for this answer only.
            message = f"The answer was written without these tools, which crashed: {', '.join(crashed)}."
            meter.errors.append(
                RunError(node="tools", code=TOOL_CRASHED, message=message, recovered=True, at=utc_now())
            )
        if meter.reading_results and all(meter.reading_results):
            message = "No figure or table could be read, so the answer rests on text only."
            meter.errors.append(
                RunError(node="multimodal", code="vision_failed", message=message, recovered=True, at=utc_now())
            )

    async def _build_manifest(self, config: ExperimentConfig, outcome: Outcome) -> RunManifest:
        return await asyncio.to_thread(self._manifest, config, outcome.versions)

    async def _result(
        self,
        question: str,
        config: ExperimentConfig,
        run_id: str,
        created_at: Any,
        outcome: Outcome,
        meter: Meter,
    ) -> RunDetail:
        run = RunDetail(
            run_id=run_id,
            question=question,
            experiment_id=config.experiment_id,
            status=RunStatus.FAILED if outcome.report is None else RunStatus.COMPLETED,
            created_at=created_at,
            finished_at=utc_now(),
            plan=outcome.state.get("plan"),
            report=outcome.report,
            answer_status=outcome.report.status if outcome.report else None,
            manifest=await self._build_manifest(config, outcome),
            draft_version=1 if outcome.report else 0,
            **_details(outcome),
        )
        return _with_trace(run, meter, outcome.latency_ms)


def _before_checking(config: ExperimentConfig) -> tuple[Any, ...]:
    """Everything that can change a first draft."""
    factors = config.factors.model_copy(update={"verification": False})
    return factors, config.retrieval, config.budget, config.prompt_set


class LangGraphRunService:
    """Implements ``mari.interfaces.RunService``."""

    def __init__(
        self,
        repository: Repository,
        system: AgentSystem,
        configs: Mapping[str, ExperimentConfig],
        manifest: ManifestBuilder,
        max_active: int = 1,
        on_finish: Callable[[RunDetail], None] | None = None,
    ) -> None:
        self._repository = repository
        self._system = system
        self._configs = configs
        self._manifest = manifest
        self._on_finish = on_finish
        # The local embedding models share one laptop GPU, so further questions wait in line.
        self._slots = asyncio.Semaphore(max_active)
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._live: dict[str, _Live] = {}
        self._changing = asyncio.Lock()

    # --- RunService ---

    async def create(self, request: CreateRunRequest) -> RunDetail:
        run = RunDetail(
            run_id=f"run-{uuid.uuid4().hex[:12]}",
            question=request.question,
            experiment_id=request.experiment_id,
            status=RunStatus.QUEUED,
            created_at=utc_now(),
        )
        config = self._configs[request.experiment_id]
        await self._save(run)
        live = await self._listen(run.run_id)
        await live.emit(StatusEvent, status=run.status)

        async def work(meter: Meter, sink: _RunSink) -> Outcome:
            return await self._system.start(
                request.question,
                config,
                run.run_id,
                request.paper_ids,
                require_review=request.require_review,
                events=sink,
                meter=meter,
            )

        self._launch(run, config, live, work)
        return run

    async def get(self, run_id: str) -> RunDetail | None:
        return await asyncio.to_thread(self._repository.run, run_id)

    async def list(self, limit: int, offset: int) -> RunList:
        return await asyncio.to_thread(self._repository.runs, limit, offset)

    async def review(self, run_id: str, review: HumanReview) -> RunDetail:
        answer = HumanReview.model_validate(review.model_dump())  # the API sends a subclass
        async with self._changing:
            run = await self._existing(run_id)
            if run.status is not RunStatus.AWAITING_REVIEW:
                if run.status is RunStatus.CANCELLED:
                    return run  # cancelled a moment earlier
                raise ReviewConflict("already_reviewed", "Another review of this answer arrived first.")
            if answer.draft_version is not None and answer.draft_version != run.draft_version:
                raise ReviewConflict(
                    "old_draft", "The answer changed after this page was loaded. Read the new version, then decide."
                )
            run = run.model_copy(update={"status": RunStatus.QUEUED})
            await self._save(run)
        config = self._configs[run.experiment_id]
        live = await self._listen(run_id)
        await live.emit(StatusEvent, status=run.status)

        async def work(meter: Meter, sink: _RunSink) -> Outcome:
            return await self._system.resume(config, run_id, answer, events=sink, meter=meter)

        self._launch(run, config, live, work)
        return run

    async def cancel(self, run_id: str) -> RunDetail:
        async with self._changing:
            task = self._tasks.get(run_id)
            if task is not None and not task.done():
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task
            run = await self._existing(run_id)
            if run.status.finished:
                return run
            return await self._finish(run, RunStatus.CANCELLED)

    async def events(self, run_id: str, after_seq: int = 0) -> AsyncIterator[RunEvent]:
        """Stored events first, then new ones, until the run has finished."""
        seq = after_seq
        while True:
            live = self._live.get(run_id)
            for payload in await asyncio.to_thread(self._repository.events, run_id, seq):
                event = _EVENT.validate_python(payload)
                seq = event.seq
                yield event
            run = await self.get(run_id)
            if run is None or run.status.finished:
                # The last event may have been written between the two reads above.
                for payload in await asyncio.to_thread(self._repository.events, run_id, seq):
                    yield _EVENT.validate_python(payload)
                return
            if live is None:
                live = await self._listen(run_id)
            async with live.changed:
                # The time limit covers an event stored just before this wait began.
                with suppress(TimeoutError):
                    await asyncio.wait_for(live.changed.wait(), 1)

    # --- Start and stop ---

    async def recover(self) -> None:
        """After a restart: continue runs that were interrupted, and close those that cannot be continued."""
        offset = 0
        while page := (await self.list(100, offset)).runs:
            offset += len(page)
            for summary in page:
                if summary.status.finished:
                    continue
                run = await self._existing(summary.run_id)
                config = self._configs.get(run.experiment_id)
                saved = config is not None and await self._system.has_checkpoint(run.run_id)
                if saved and run.status is RunStatus.AWAITING_REVIEW:
                    continue
                if config is None or not saved:
                    await self._close_interrupted(run)
                    continue
                live = await self._listen(run.run_id)
                self._launch(run, config, live, self._continue(run.run_id, config))

    def _continue(self, run_id: str, config: ExperimentConfig) -> Any:
        async def work(meter: Meter, sink: _RunSink) -> Outcome:
            return await self._system.resume(config, run_id, events=sink, meter=meter)

        return work

    async def _close_interrupted(self, run: RunDetail) -> None:
        error = RunError(
            node="run",
            code="interrupted",
            message="The application stopped during this run, and there is no checkpoint to continue from.",
            recovered=False,
            at=utc_now(),
        )
        await (await self._listen(run.run_id)).error(error)
        await self._finish(run.model_copy(update={"errors": [*run.errors, error]}), RunStatus.FAILED)

    async def close(self) -> None:
        """Stop working without marking runs as cancelled, so that ``recover`` can continue them."""
        tasks = [t for t in self._tasks.values() if not t.done()]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    # --- One run ---

    def _launch(self, run: RunDetail, config: ExperimentConfig, live: _Live, work: Any) -> None:
        task = asyncio.create_task(self._execute(run, config, live, work), name=run.run_id)
        self._tasks[run.run_id] = task
        task.add_done_callback(lambda _: self._tasks.pop(run.run_id, None))

    async def _execute(self, run: RunDetail, config: ExperimentConfig, live: _Live, work: Any) -> None:
        async with self._slots:
            run = run.model_copy(update={"status": RunStatus.RUNNING})
            await self._save(run)
            await live.emit(StatusEvent, status=run.status)
            meter = Meter(config.budget, run.usage, run.tool_calls, run.errors)
            sink = _RunSink(self, run, live, meter)
            started = time.perf_counter()
            try:
                outcome: Outcome = await work(meter, sink)
            except asyncio.CancelledError:
                # Keep what was spent. ``cancel`` or ``recover`` decides what happens to the run.
                await asyncio.shield(self._save(_with_trace(sink.run, meter, _ms_since(started))))
                raise
            except Exception as error:  # a bug here must not leave a run 'running' for ever
                problem = RunError(node="run", code="internal", message=str(error), recovered=False, at=utc_now())
                meter.errors.append(problem)
                outcome = Outcome(None)
            run = _with_trace(sink.run, meter, outcome.latency_ms)
            report = outcome.report or run.report
            is_new = report is not None and report != run.report
            run = run.model_copy(
                update={
                    "plan": outcome.state.get("plan") or run.plan,
                    "manifest": await asyncio.to_thread(self._manifest, config, outcome.versions),
                    "report": report,
                    "answer_status": report.status if report else None,
                    "draft_version": run.draft_version + is_new,
                    **({} if outcome.report is None and run.report is not None else _details(outcome)),
                }
            )
            if outcome.report is None:
                await self._finish(run, RunStatus.FAILED)
                return
            if (rejection := outcome.rejection) is not None:
                reason = RunError(
                    node="review",
                    code="rejected",
                    message=rejection.comment or "The reviewer rejected this answer.",
                    recovered=True,
                    at=utc_now(),
                )
                await self._finish(run.model_copy(update={"errors": [*run.errors, reason]}), RunStatus.CANCELLED)
                return
            await asyncio.to_thread(self._repository.save_evidence, outcome.report.evidence)
            await live.emit(ReportEvent, report=outcome.report)
            if outcome.waiting:
                await self._save(run.model_copy(update={"status": RunStatus.AWAITING_REVIEW}))
                await live.emit(StatusEvent, status=RunStatus.AWAITING_REVIEW)
            else:
                await self._finish(run, RunStatus.COMPLETED)

    async def _finish(self, run: RunDetail, status: RunStatus) -> RunDetail:
        run = run.model_copy(update={"status": status, "finished_at": utc_now()})
        # The event comes first: whoever sees the final status can rely on every event being stored.
        await (await self._listen(run.run_id)).emit(StatusEvent, status=status)
        await self._save(run)
        self._live.pop(run.run_id, None)
        with suppress(Exception):  # old checkpoints only take up space
            await self._system.forget(run.run_id)
        if self._on_finish is not None:
            self._on_finish(run)
        return run

    async def _save(self, run: RunDetail) -> None:
        await asyncio.to_thread(self._repository.save_run, run)

    async def _existing(self, run_id: str) -> RunDetail:
        run = await self.get(run_id)
        if run is None:
            raise KeyError(run_id)
        return run

    async def _listen(self, run_id: str) -> _Live:
        if run_id not in self._live:
            stored = await asyncio.to_thread(self._repository.events, run_id, 0)
            self._live.setdefault(run_id, _Live(self._repository, run_id, stored[-1]["seq"] if stored else 0))
        return self._live[run_id]


class _RunSink:
    """Forwards events, and saves the run after every step so that its cost survives a crash."""

    def __init__(self, service: LangGraphRunService, run: RunDetail, live: _Live, meter: Meter) -> None:
        self._service = service
        self._live = live
        self._meter = meter
        self._started = time.perf_counter()
        self.run = run

    async def step(
        self, role: AgentRole, node: str, state: StepState, sub_question_id: str | None, message: str
    ) -> None:
        await self._live.step(role, node, state, sub_question_id, message)
        if state == "finished":
            await self._service._save(_with_trace(self.run, self._meter, _ms_since(self._started)))

    async def plan(self, plan: ResearchPlan) -> None:
        self.run = self.run.model_copy(update={"plan": plan})
        await self._live.emit(PlanEvent, plan=plan)

    async def tool(self, call: ToolCallRecord) -> None:
        await self._live.tool(call)

    async def error(self, error: RunError) -> None:
        await self._live.error(error)


def _ms_since(started: float) -> float:
    return (time.perf_counter() - started) * 1000


def _with_trace(run: RunDetail, meter: Meter, latency_ms: float = 0) -> RunDetail:
    costs = [u.cost_usd for u in meter.usage]
    totals = RunTotals(
        llm_calls=sum(u.attempts for u in meter.usage),
        tool_calls=len(meter.tool_calls),
        input_tokens=sum(u.input_tokens for u in meter.usage),
        output_tokens=sum(u.output_tokens for u in meter.usage),
        cost_usd=None if None in costs else sum(c for c in costs if c is not None),
        latency_ms=run.totals.latency_ms + latency_ms,
    )
    return run.model_copy(
        update={
            "usage": list(meter.usage),
            "tool_calls": list(meter.tool_calls),
            "errors": list(meter.errors),
            "totals": totals,
        }
    )


@asynccontextmanager
async def open_checkpointer(database_url: str) -> AsyncIterator[Any]:
    """PostgreSQL keeps checkpoints across restarts. With SQLite they live only as long as the program."""
    url = make_url(database_url)
    if url.get_backend_name() != "postgresql":
        from langgraph.checkpoint.memory import InMemorySaver

        yield InMemorySaver(serde=checkpoint_serializer())
        return

    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
    from psycopg.rows import dict_row
    from psycopg_pool import AsyncConnectionPool

    conninfo = url.set(drivername="postgresql").render_as_string(hide_password=False)
    options = {"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row}
    async with AsyncConnectionPool(conninfo, min_size=1, max_size=4, kwargs=options, open=False) as pool:
        saver = AsyncPostgresSaver(pool, serde=checkpoint_serializer())
        await saver.setup()
        yield saver


@asynccontextmanager
async def open_run_service(
    settings: Settings, repository: Repository, llm: ChatModel, visuals: VisualReader | None
) -> AsyncIterator[LangGraphRunService]:
    """Everything the HTTP API needs from the agents. The MCP server has to be running at ``settings.mcp_url``.

    Use it around the web server, on the loop of ``mari.runtime.run``.
    """
    async with open_checkpointer(settings.database_url) as checkpointer:
        system = AgentSystem(llm=llm, tools=settings.mcp_url, visuals=visuals, checkpointer=checkpointer)
        configs = load_experiments(settings.config_dir / "experiments")
        manifest = manifest_builder(settings, repository)
        trace = partial(send_trace, url=settings.tracing_url)
        service = LangGraphRunService(repository, system, configs, manifest, on_finish=trace)
        await service.recover()
        try:
            yield service
        finally:
            await service.close()
