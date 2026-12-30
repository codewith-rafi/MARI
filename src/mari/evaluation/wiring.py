"""Connects the experiments to the real parts of the platform."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from pathlib import Path

from ..agents import service
from ..agents.service import QuestionRunner
from ..agents.system import AgentSystem, manifest_builder
from ..config import Settings
from ..contracts.agents import SharedDraft
from ..contracts.api import ExperimentOverview, RunDetail, RunStatus, RunTotals
from ..contracts.base import utc_now
from ..contracts.benchmark import BenchmarkQuestion
from ..contracts.experiment import ExperimentConfig
from ..contracts.retrieval import RankedIds
from ..db.repository import Repository
from ..providers.llm import OpenAICompatibleModel
from ..providers.pricing import PriceTable
from ..runtime import checkpoint_serializer
from ..storage import PaperFiles
from ..tracing import send_trace
from .components import check_graph, check_search, check_visual_search, render_graph, render_search
from .matching import StoredSources
from .records import Campaign
from .runner import DraftFailed


def experiments_dir(settings: Settings) -> Path:
    return settings.data_dir / "experiments"


def make_sources(settings: Settings) -> StoredSources:
    return StoredSources(Repository.from_url(settings.database_url), PaperFiles(settings.papers_dir))


class PlatformAnswerer:
    """The agents, through the same entry point for every condition."""

    stand_in = False

    def __init__(self, runner: QuestionRunner, tracing_url: str = "") -> None:
        self._runner = runner
        self._tracing_url = tracing_url

    async def answer(self, question: str, config: ExperimentConfig, run_id: str) -> tuple[RunDetail, RankedIds]:
        run, ranked = await self._runner.answer(question, config, run_id)
        send_trace(run, self._tracing_url)
        return run, ranked

    async def draft(self, question: str, configs: Sequence[ExperimentConfig], run_id: str) -> SharedDraft:
        try:
            return await self._runner.draft(question, configs, run_id)
        except service.DraftFailed as failure:
            raise DraftFailed({c.experiment_id: failed_run(failure, question, c, run_id) for c in configs}) from failure

    async def finish(self, shared: SharedDraft, config: ExperimentConfig, run_id: str) -> tuple[RunDetail, RankedIds]:
        run, ranked = await self._runner.finish(shared, config, run_id)
        send_trace(run, self._tracing_url)
        return run, ranked


def failed_run(
    failure: service.DraftFailed, question: str, config: ExperimentConfig, draft_id: str
) -> tuple[RunDetail, RankedIds]:
    """The failed answer of one of the conditions that needed the draft."""
    now = utc_now()
    changes = {"experiment_id": config.experiment_id, "config_hash": config.config_hash}
    run = RunDetail(
        run_id=f"{draft_id}-{config.experiment_id.lower()}",
        question=question,
        experiment_id=config.experiment_id,
        status=RunStatus.FAILED,
        created_at=now,
        finished_at=now,
        totals=RunTotals(
            llm_calls=sum(u.attempts for u in failure.usage),
            tool_calls=len(failure.tool_calls),
            latency_ms=failure.latency_ms,
        ),
        plan=failure.plan,
        manifest=failure.manifest.model_copy(update=changes),
        usage=failure.usage,
        tool_calls=failure.tool_calls,
        errors=failure.errors,
        shared_draft_id=draft_id,
    )
    return run, failure.retrieved


@asynccontextmanager
async def make_answerer(settings: Settings) -> AsyncIterator[PlatformAnswerer]:
    """The real system. The MCP server has to be running at ``settings.mcp_url``."""
    from langgraph.checkpoint.memory import InMemorySaver

    from ..multimodal import VlmInterpreter

    repository, prices = Repository.from_url(settings.database_url), make_prices(settings)
    reader = VlmInterpreter.from_settings(settings, repository, OpenAICompatibleModel(settings.vlm, prices))
    # Checkpoints in memory let a failed run still report what it had found.
    system = AgentSystem(
        llm=OpenAICompatibleModel(settings.llm, prices),
        tools=settings.mcp_url,
        visuals=reader,
        checkpointer=InMemorySaver(serde=checkpoint_serializer()),
    )
    yield PlatformAnswerer(QuestionRunner(system, manifest_builder(settings, repository)), settings.tracing_url)


def make_prices(settings: Settings) -> PriceTable:
    return PriceTable.load(settings.config_dir / "pricing.yaml")


def read_overview(settings: Settings) -> ExperimentOverview | None:
    """For ``create_app(experiments=...)``: the newest reported campaign on the test questions.

    Stand-in and development campaigns are never shown as results. None means that there is nothing to show yet.
    """
    newest: tuple[float, Path] | None = None
    for path in experiments_dir(settings).glob("*/report/overview.json"):
        campaign = Campaign.model_validate_json((path.parents[1] / "campaign.json").read_text(encoding="utf-8"))
        if not campaign.stand_in and campaign.split.value == "test":
            newest = max(newest or (0.0, path), (path.stat().st_mtime, path))
    return ExperimentOverview.model_validate_json(newest[1].read_text(encoding="utf-8")) if newest else None


async def run_search_check(
    settings: Settings, questions: Sequence[BenchmarkQuestion], configs: Sequence[ExperimentConfig], split: str
) -> tuple[str, str]:
    from ..multimodal import QdrantVisualRetriever, SiglipEmbedder
    from ..retrieval.factory import make_passage_retriever

    texts = make_passage_retriever(settings)
    await texts.open()
    found = await check_search(texts, questions, configs)
    repository = Repository.from_url(settings.database_url)
    visuals = QdrantVisualRetriever.from_settings(settings, repository, SiglipEmbedder.from_settings(settings))
    images = await check_visual_search(visuals, questions)
    data = {"split": split, "index_version": texts.index_version, "text": found, "visual_hit_5": images}
    return render_search(found, images, split), json.dumps(data, indent=1)


async def run_graph_check(settings: Settings, questions: Sequence[BenchmarkQuestion], split: str) -> tuple[str, str]:
    from ..graph.factory import make_graph_store

    store = make_graph_store(settings, Repository.from_url(settings.database_url))
    try:
        await store.open()
        checks = await check_graph(store, questions)
        version = store.graph_version
    finally:
        await store.close()
    rows = [{"question": c.question_id, **c.relation.model_dump(), "outcome": c.outcome} for c in checks]
    return render_graph(checks, split), json.dumps({"split": split, "graph_version": version, "rows": rows}, indent=1)
