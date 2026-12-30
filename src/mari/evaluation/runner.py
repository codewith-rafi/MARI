"""Runs every condition on every question, in an order that treats the conditions alike, and can always continue."""

from __future__ import annotations

import asyncio
import random
import uuid
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Protocol

from ..contracts.agents import SharedDraft
from ..contracts.api import RunDetail, RunStatus
from ..contracts.base import utc_now
from ..contracts.benchmark import BenchmarkQuestion, QuestionResult
from ..contracts.experiment import ExperimentConfig, draft_pairs
from ..contracts.mcp_tools import ToolErrorCode
from ..contracts.retrieval import RankedIds
from ..contracts.trace import LLMUsage, RunManifest
from .benchmark import question_hash
from .costs import distinct, spent
from .records import Campaign, CampaignError, CampaignStore, Interruption, ModelVersion, StoredAnswer, StoredDraft
from .versions import VersionProbe

#: Faults of the surroundings, not of the condition being tested. They pause the campaign and are never scored.
PAUSE_CODES = frozenset(
    {"no_api_key", "http_401", "http_402", "http_403", "http_429", "http_500", "http_502", "http_503", "http_504"}
    | {"unavailable", "tools_unavailable", "retrieval_unavailable", "vision_unavailable"}
)
#: Parts of the manifest that must stay the same for the whole campaign.
_FROZEN = ("corpus_version", "corpus_sha256", "index_version", "graph_version", "llm", "vlm", "text_embedding")
_FROZEN += ("reranker", "visual_embedding", "visual_index_version", "chunking", "code_version")
_FROZEN_TABLES = ("prompt_hashes", "model_settings")
#: One failed run is a result. This many in a row look like a fault that would spoil the whole campaign.
MAX_FAILURES_IN_A_ROW = 4
STAND_IN_MODELS = frozenset({"stand-in", "scripted"})


class Answerer(Protocol):
    """The system under test. It receives the question text only: no type, papers or answer key."""

    stand_in: bool

    async def answer(self, question: str, config: ExperimentConfig, run_id: str) -> tuple[RunDetail, RankedIds]: ...

    async def draft(self, question: str, configs: Sequence[ExperimentConfig], run_id: str) -> SharedDraft:
        """Work up to the first draft, for conditions that differ only in what happens to it afterwards."""

    async def finish(
        self, shared: SharedDraft, config: ExperimentConfig, run_id: str
    ) -> tuple[RunDetail, RankedIds]: ...


class DraftFailed(Exception):
    """No draft came out, for a reason that is the system's own. Every condition that needed it has failed.

    ``runs`` holds the failed run of each of them, with the same draft id, usage and errors.
    """

    def __init__(self, runs: dict[str, tuple[RunDetail, RankedIds]]) -> None:
        super().__init__("the draft failed")
        self.runs = runs


@dataclass
class Progress:
    done: int
    total: int
    spent_usd: float | None
    message: str


@dataclass
class RunOutcome:
    completed: int = 0
    stopped: str | None = None
    versions: set[str] = field(default_factory=set)


@dataclass(frozen=True)
class Task:
    """What is done in one go for one question: one condition, or two that continue from one draft."""

    configs: tuple[ExperimentConfig, ...]
    shares: tuple[ExperimentConfig, ...] = ()  # everyone who may continue from the draft; empty without one
    draft: StoredDraft | None = None  # written before an interruption


type Plan = list[tuple[BenchmarkQuestion, list[Task]]]


def is_current(answer: StoredAnswer, question: BenchmarkQuestion, config: ExperimentConfig) -> bool:
    manifest = answer.result.manifest
    return answer.question_hash == question_hash(question) and manifest.config_hash == config.config_hash


def left_to_do(plan: Plan) -> Counter[str]:
    """How many answers each condition still lacks."""
    return Counter(c.experiment_id for _, tasks in plan for task in tasks for c in task.configs)


def pending(
    campaign: Campaign,
    questions: Sequence[BenchmarkQuestion],
    answers: dict[tuple[str, str], StoredAnswer],
    drafts: dict[str, StoredDraft] | None = None,
    *,
    version: str | None = None,
    repeat_outdated: bool = False,
) -> Plan:
    """What is left to do, question by question.

    All conditions answer one question right after each other, in random order. A model update or a slow hour then hits
    all of them, not just the last one. ``version`` is the current model version. With ``repeat_outdated``, answers from
    another version are done again.
    """
    order = sorted(questions, key=lambda q: q.question_id)
    random.Random(campaign.seed).shuffle(order)
    by_id = {config.experiment_id: config for config in campaign.experiments}
    shared = draft_pairs(campaign.experiments)
    plan: Plan = []
    for question in order:

        def missing(config: ExperimentConfig, question: BenchmarkQuestion = question) -> bool:
            answer = answers.get((config.experiment_id, question.question_id))
            if answer is None or not is_current(answer, question, config):
                return True
            return repeat_outdated and answer.model_version.name != version

        tasks = []
        for config in campaign.experiments:
            if config.experiment_id in shared.values():
                continue
            if base := shared.get(config.experiment_id):
                pair = (by_id[base], config)
                task = _shared_task(question, pair, answers, (drafts or {}).get(question.question_id), missing, version)
                tasks += [task] if task else []
            elif missing(config):
                tasks.append(Task((config,)))
        random.Random(f"{campaign.seed}:{question.question_id}").shuffle(tasks)
        if tasks:
            plan.append((question, tasks))
    return plan


def _shared_task(
    question: BenchmarkQuestion,
    pair: tuple[ExperimentConfig, ExperimentConfig],
    answers: dict[tuple[str, str], StoredAnswer],
    draft: StoredDraft | None,
    missing: Callable[[ExperimentConfig], bool],
    version: str | None,
) -> Task | None:
    """Continue from the stored draft if it still fits. Otherwise do both conditions again, from one new draft."""
    ids = [None if missing(c) else answers[c.experiment_id, question.question_id].result.shared_draft_id for c in pair]
    if ids[0] is not None and ids[0] == ids[1]:
        return None
    fits = (
        draft is not None
        and draft.question_hash == question_hash(question)
        and version in (None, draft.model_version.name)
        and all(draft.shared.config_hashes.get(c.experiment_id) == c.config_hash for c in pair)
    )
    if not fits:
        return Task(pair, pair)
    assert draft is not None
    todo = tuple(c for c, used in zip(pair, ids, strict=True) if used != draft.shared.draft_id)
    return Task(todo, pair, draft)


class FrozenSettings:
    """The settings every answer so far was produced with.

    A condition that does not use a part leaves its version empty or 'none', so only two known values can disagree.
    """

    def __init__(self, manifests: Iterable[RunManifest]) -> None:
        self._known: dict[str, object] = {}
        for manifest in manifests:
            self.add(manifest)

    @staticmethod
    def _filled(manifest: RunManifest) -> dict[str, object]:
        values: dict[str, object] = {name: getattr(manifest, name) for name in _FROZEN}
        for table in _FROZEN_TABLES:
            values |= {f"{table}: {name}": value for name, value in getattr(manifest, table).items()}
        return {name: value for name, value in values.items() if value and value != "none"}

    def add(self, manifest: RunManifest) -> None:
        self._known = self._filled(manifest) | self._known

    def changed(self, manifest: RunManifest) -> list[str]:
        return [name for name, value in self._filled(manifest).items() if self._known.get(name, value) != value]


class CampaignRunner:
    def __init__(
        self,
        store: CampaignStore,
        answerer: Answerer,
        questions: Sequence[BenchmarkQuestion],
        probe: VersionProbe,
        *,
        max_cost_usd: float | None,
        check_version_every: int = 5,
        notify: Callable[[Progress], None] = lambda _: None,
    ) -> None:
        self._store = store
        self._campaign = store.campaign()
        if self._campaign.stand_in != answerer.stand_in:
            raise CampaignError("Stand-in answers and real answers cannot be mixed in one campaign.")
        self._answerer = answerer
        self._questions = questions
        self._probe = probe
        self._max_cost = max_cost_usd
        self._every = check_version_every
        self._notify = notify
        self._stop: str | None = None

    async def run(self, repeat_outdated: bool = False) -> RunOutcome:
        with self._store.lock():
            return await self._run(repeat_outdated)

    async def _run(self, repeat_outdated: bool) -> RunOutcome:
        version = await self._probe()
        answers = self._store.answers()
        plan = pending(
            self._campaign, self._questions, answers, self._store.drafts(), version=version.name,
            repeat_outdated=repeat_outdated,
        )  # fmt: skip
        self._answers = answers
        self._frozen = FrozenSettings(a.result.manifest for a in answers.values())
        self._failed_in_a_row = 0
        self._lost_in_a_row: Counter[str] = Counter()
        paid = self._store.usage()
        self._paid = {u.call_id for u in paid}
        self._spent = spent(paid)
        self._total = left_to_do(plan).total()
        outcome = RunOutcome(versions={version.name})
        self._version = version
        queue = iter(enumerate(plan))

        async def worker() -> None:
            for position, (question, tasks) in queue:
                if position and position % self._every == 0:
                    await self._check_version(outcome)
                for task in tasks:
                    if self._must_stop():
                        return
                    if task.shares:
                        await self._answer_from_one_draft(question, task, outcome)
                    else:
                        await self._answer(question, task.configs[0], outcome)

        async with asyncio.TaskGroup() as group:
            for _ in range(self._campaign.parallel):
                group.create_task(worker())
        outcome.stopped = self._stop
        return outcome

    def _must_stop(self) -> bool:
        if self._stop is None and self._max_cost is not None:
            if self._spent is None:
                self._stop = "The cost of a call is unknown, so the spending limit cannot be kept."
            elif self._spent >= self._max_cost:
                self._stop = f"The spending limit of ${self._max_cost:.2f} is reached."
        return self._stop is not None

    async def _check_version(self, outcome: RunOutcome) -> None:
        try:
            self._version = await self._probe()
        except CampaignError:
            return  # the page may be down for a moment; the last known version stays on record with its own time
        outcome.versions.add(self._version.name)

    def _pause(
        self, question: BenchmarkQuestion, config: ExperimentConfig, code: str, text: str, usage: list[LLMUsage]
    ) -> None:
        self._store.add_interruption(
            Interruption(
                experiment_id=config.experiment_id,
                question_id=question.question_id,
                code=code,
                message=text[:500],
                usage=usage,
                at=utc_now(),
            )
        )
        self._stop = self._stop or f"Paused at {config.experiment_id} {question.question_id}: {text} ({code})"

    def _run_id(self, name: str) -> str:
        return f"{self._campaign.campaign_id}-{name.lower()}-{uuid.uuid4().hex[:12]}"

    def _raised(self, question: BenchmarkQuestion, config: ExperimentConfig, error: Exception) -> None:
        """An unknown exception is a bug in the program. Scoring it as a wrong answer would hide it."""
        usage = list(getattr(error, "usage", []))
        self._add_spending(usage)
        code = getattr(error, "code", None) or type(error).__name__
        self._pause(question, config, str(code), str(error) or repr(error), usage)

    async def _answer(self, question: BenchmarkQuestion, config: ExperimentConfig, outcome: RunOutcome) -> None:
        version = self._version
        try:
            run, ranked = await self._answerer.answer(question.question, config, self._run_id(config.experiment_id))
        except Exception as error:
            self._raised(question, config, error)
            return
        if self._save(question, config, run, ranked, version, outcome):
            self._count_failures(run)

    async def _answer_from_one_draft(self, question: BenchmarkQuestion, task: Task, outcome: RunOutcome) -> None:
        """The draft is stored before anyone continues, so a stop in between never pays for it twice."""
        draft = task.draft
        if draft is None:
            version = self._version
            try:
                name = "-".join(c.experiment_id for c in task.shares)
                shared = await self._answerer.draft(question.question, task.shares, self._run_id(name))
            except DraftFailed as failure:
                runs = [failure.runs[c.experiment_id] for c in task.configs]
                saved = [
                    self._save(question, config, run, ranked, version, outcome)
                    for config, (run, ranked) in zip(task.configs, runs, strict=True)
                ]
                if all(saved):
                    self._count_failures(runs[0][0])  # one fault, not two
                return
            except Exception as error:
                self._raised(question, task.configs[0], error)
                return
            self._add_spending(shared.usage)
            old = self._store.drafts().get(question.question_id)
            draft = StoredDraft(
                campaign_id=self._campaign.campaign_id,
                stand_in=self._campaign.stand_in,
                question_id=question.question_id,
                question_hash=question_hash(question),
                model_version=version,
                shared=shared,
                superseded=old.superseded + 1 if old else 0,
            )
            self._store.save_draft(draft)
        for config in task.configs:
            # Handing in the unchecked draft costs nothing. Checking it does.
            if config.factors.verification and self._must_stop():
                return
            try:
                run, ranked = await self._answerer.finish(draft.shared, config, self._run_id(config.experiment_id))
            except Exception as error:
                self._raised(question, config, error)
                return
            if run.shared_draft_id != draft.shared.draft_id:
                self._pause(question, config, "wrong_draft", "The answer does not name the draft it came from.", [])
                return
            if not self._save(question, config, run, ranked, draft.model_version, outcome):
                return
            self._count_failures(run)

    def _save(
        self, question: BenchmarkQuestion, config: ExperimentConfig, run: RunDetail, ranked: RankedIds,
        version: ModelVersion, outcome: RunOutcome,
    ) -> bool:  # fmt: skip
        """Check and store one answer. False when the campaign has to pause instead."""
        self._add_spending(run.usage)
        fatal = next((e for e in run.errors if not e.recovered and e.code in PAUSE_CODES), None)
        if run.status is not RunStatus.COMPLETED and fatal:
            self._pause(question, config, fatal.code, fatal.message, run.usage)
            return False
        manifest = run.manifest
        if manifest is None or run.status not in (RunStatus.COMPLETED, RunStatus.FAILED):
            text = "The run ended without a manifest or a final status."
            self._pause(question, config, "incomplete_run", text, run.usage)
            return False
        if problem := self._problem(manifest, run.usage, config):
            self._pause(question, config, "settings_changed", problem, run.usage)
            return False
        self._frozen.add(manifest)
        key = (config.experiment_id, question.question_id)
        previous = self._answers.get(key)
        answer = StoredAnswer(
            campaign_id=self._campaign.campaign_id,
            stand_in=self._campaign.stand_in,
            question_hash=question_hash(question),
            model_version=version,
            status=run.status,
            superseded=previous.superseded + 1 if previous else 0,
            result=QuestionResult(
                question_id=question.question_id,
                run_id=run.run_id,
                manifest=manifest,
                report=run.report if run.status is RunStatus.COMPLETED else None,
                retrieved=ranked,
                usage=run.usage,
                tool_calls=run.tool_calls,
                errors=run.errors,
                first_draft=run.first_draft,
                first_verification=run.first_verification,
                verification=run.verification,
                evidence_shown=run.evidence_shown,
                shared_draft_id=run.shared_draft_id,
                latency_ms=run.totals.latency_ms,
                finished_at=run.finished_at or utc_now(),
            ),
        )
        self._store.save_answer(answer)
        self._answers[key] = answer
        outcome.completed += 1
        what = f"{config.experiment_id} {question.question_id}: {run.status.value}"
        self._notify(Progress(outcome.completed, self._total, self._spent, what))
        return True

    def _count_failures(self, run: RunDetail) -> None:
        self._failed_in_a_row = 0 if run.status is RunStatus.COMPLETED else self._failed_in_a_row + 1
        if self._failed_in_a_row >= MAX_FAILURES_IN_A_ROW:
            last = run.errors[-1].message if run.errors else "no reason given"
            self._stop = f"{self._failed_in_a_row} runs failed one after another. The last one said: {last}"
        for part in _lost_parts(run):
            self._lost_in_a_row[part] += 1
            if self._lost_in_a_row[part] >= MAX_FAILURES_IN_A_ROW:
                self._stop = (
                    f"{part} did not work in {self._lost_in_a_row[part]} runs one after another, so these answers were "
                    "written without it. Repair it, and start a new campaign if the comparison needs it."
                )
        for part in _working_parts(run):
            self._lost_in_a_row[part] = 0

    def _add_spending(self, usage: list[LLMUsage]) -> None:
        new = [u for u in distinct(usage) if u.call_id not in self._paid]
        self._paid |= {u.call_id for u in new}
        extra = spent(new)
        self._spent = None if self._spent is None or extra is None else self._spent + extra

    def _problem(self, manifest: RunManifest, usage: list[LLMUsage], config: ExperimentConfig) -> str | None:
        if manifest.experiment_id != config.experiment_id or manifest.config_hash != config.config_hash:
            return "The answer was produced under a different configuration than the one requested."
        models = {manifest.llm, manifest.vlm, *(u.served_model for u in usage)}
        if not self._campaign.stand_in and models & STAND_IN_MODELS:
            return "A stand-in model answered in a real campaign."
        if changed := self._frozen.changed(manifest):
            return (
                f"These settings changed since the campaign started: {', '.join(changed)}. "
                "Restore them, or start a new campaign."
            )
        return None


_VISION = "The vision model"


def _working_parts(run: RunDetail) -> set[str]:
    lost_vision = any(e.code == "vision_failed" for e in run.errors)
    works = {call.tool for call in run.tool_calls if call.ok}
    return works | ({_VISION} if any(u.images for u in run.usage) and not lost_vision else set())


def _lost_parts(run: RunDetail) -> set[str]:
    """Parts that the run had to do without. One such run is a result; several in a row are a fault."""
    crashed = {call.tool for call in run.tool_calls if call.error_code == ToolErrorCode.INTERNAL}
    lost = {_VISION} if any(e.code == "vision_failed" for e in run.errors) else set()
    return (crashed - _working_parts(run)) | lost


def current_version(answers: Sequence[StoredAnswer]) -> ModelVersion | None:
    """The version of the most recent answer."""
    return max(answers, key=lambda a: a.result.finished_at).model_version if answers else None
