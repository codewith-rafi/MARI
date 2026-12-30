"""Runs the workflow for one question: opens the tools, applies the limits, and collects what the run did."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from langgraph.types import Command
from mcp.server.mcpserver import MCPServer

from ..code_version import code_version
from ..config import ModelEndpoint, Settings
from ..contracts.agents import HumanReview, ReviewAction, SharedDraft, VerificationResult
from ..contracts.base import EvidenceId, PaperId, utc_now
from ..contracts.experiment import ExperimentConfig, RetrievalFactor
from ..contracts.report import ResearchReport
from ..contracts.retrieval import RankedIds
from ..contracts.trace import LLMUsage, RunError, RunManifest, ToolCallRecord
from ..db.repository import Repository
from ..mcp_server.client import ToolClient, ToolsUnavailable
from ..prompts import prompt_hashes
from ..providers.llm import ChatModel, LLMError
from .context import EventSink, Meter, NoEvents, RunContext, RunFailed, VisualReader
from .evidence_pack import fuse
from .synthesis import pack_of
from .workflow import build_graph

_log = logging.getLogger(__name__)


@dataclass
class Outcome:
    """Everything one run produced. ``report`` is None when it failed, and ``waiting`` when a person has to look."""

    report: ResearchReport | None
    waiting: bool = False
    state: dict[str, Any] = field(default_factory=dict)
    usage: list[LLMUsage] = field(default_factory=list)
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    errors: list[RunError] = field(default_factory=list)
    versions: dict[str, str] = field(default_factory=dict)
    latency_ms: float = 0
    failure: Exception | None = None

    @property
    def rejection(self) -> HumanReview | None:
        """Set when a person rejected the answer. ``report`` is then a draft that nobody approved."""
        review = self.state.get("review")
        return review if review is not None and review.action is ReviewAction.REJECT else None

    @property
    def verification(self) -> VerificationResult | None:
        """The last verdict on every claim, also on those that were left out or removed since."""
        verdicts = self.state.get("last_verdicts")
        return VerificationResult(verdicts=[v for _, v in sorted(verdicts.items())]) if verdicts else None

    @property
    def evidence_shown(self) -> list[EvidenceId]:
        """What the writer of the first draft saw. Nothing is searched after that, so it can be rebuilt."""
        if self.state.get("first_draft") is None or self.state["config"].factors.retrieval is RetrievalFactor.NONE:
            return []
        return [r.evidence_id for r in pack_of(self.state, self.state["config"]).records]

    @property
    def retrieved(self) -> RankedIds:
        """One ranking for the whole question, for recall, MRR and nDCG.

        Every search counts the same, whichever sub-question, round or agent it came from. Passages that only the graph
        found are not here, because the graph gives no ranking of its own. They are in ``evidence_shown`` when used.
        """
        findings = [f for _, f in sorted((self.state.get("findings") or {}).items())]
        visual = [f for _, f in sorted((self.state.get("visual_findings") or {}).items())]
        return RankedIds(
            chunk_ids=fuse(ranking for f in findings for ranking in f.rankings),
            element_ids=fuse(ranking for f in visual for ranking in f.rankings),
        )


class AgentSystem:
    """The agents, ready to answer. It keeps nothing between runs except the checkpoints."""

    def __init__(
        self,
        *,
        llm: ChatModel,
        tools: str | MCPServer,
        visuals: VisualReader | None = None,
        checkpointer: Any = None,
    ) -> None:
        self._llm = llm
        self._tools = tools
        self._visuals = visuals
        self._checkpointer = checkpointer

    async def start(
        self,
        question: str,
        config: ExperimentConfig,
        run_id: str,
        paper_ids: Sequence[PaperId] | None = None,
        *,
        require_review: bool = False,
        draft_only: bool = False,
        events: EventSink | None = None,
        meter: Meter | None = None,
    ) -> Outcome:
        """``draft_only`` stops after the first draft, for ``finish``. There is no report then."""
        state = {
            "run_id": run_id,
            "question": question,
            "paper_ids": list(paper_ids) if paper_ids else None,
            "config": config,
            "require_review": require_review,
            "draft_only": draft_only,
        }
        return await self._run(state, config, run_id, events, meter)

    async def finish(
        self, shared: SharedDraft, config: ExperimentConfig, run_id: str, *, meter: Meter | None = None
    ) -> Outcome:
        """Continue from a draft that was written earlier, possibly by another process."""
        shared = shared.model_copy(deep=True)
        state = {
            "run_id": run_id,
            "question": shared.question,
            "paper_ids": None,
            "config": config,
            "findings": shared.findings,
            "visual_findings": shared.visual_findings,
            "draft": shared.draft,
            "first_draft": shared.draft,
            "revision": 0,
            "versions": shared.versions,
            **({"plan": shared.plan} if shared.plan else {}),
        }
        meter = meter or Meter(
            config.budget, shared.usage, shared.tool_calls, shared.errors, spent_s=shared.latency_ms / 1000
        )
        # Without a check there is nothing left that needs a tool.
        return await self._run(state, config, run_id, None, meter, needs_tools=config.factors.verification)

    async def resume(
        self,
        config: ExperimentConfig,
        run_id: str,
        review: HumanReview | None = None,
        *,
        events: EventSink | None = None,
        meter: Meter | None = None,
    ) -> Outcome:
        """Continue from the last checkpoint: with a person's answer, or after a restart without one."""
        meter = meter or Meter(config.budget)
        if review is not None and review.action is ReviewAction.REVISE:
            meter.grant_review()
        graph_input = Command(resume=review.model_dump(mode="json")) if review is not None else None
        return await self._run(graph_input, config, run_id, events, meter)

    async def has_checkpoint(self, run_id: str) -> bool:
        if self._checkpointer is None:
            return False
        return await self._checkpointer.aget_tuple({"configurable": {"thread_id": run_id}}) is not None

    async def forget(self, run_id: str) -> None:
        """Delete the checkpoints of a finished run. Its report and trace are stored elsewhere."""
        if self._checkpointer is not None:
            await self._checkpointer.adelete_thread(run_id)

    async def _run(
        self,
        graph_input: Any,
        config: ExperimentConfig,
        run_id: str,
        events: EventSink | None,
        meter: Meter | None,
        *,
        needs_tools: bool = True,
    ) -> Outcome:
        budget = config.budget
        context = RunContext(
            config=config,
            llm=self._llm,
            meter=meter or Meter(budget),
            visuals=self._visuals,
            events=events or NoEvents(),
        )
        outcome = Outcome(
            None,
            usage=context.meter.usage,
            tool_calls=context.meter.tool_calls,
            errors=context.meter.errors,
            versions=context.versions,
        )
        started = time.perf_counter()
        try:
            async with asyncio.timeout(max(0, budget.run_timeout_s - context.meter.spent_s)):
                if config.factors.retrieval is RetrievalFactor.NONE or not needs_tools:
                    await self._invoke(graph_input, context, run_id, outcome)
                else:
                    async with ToolClient(
                        self._tools, timeout_s=budget.tool_timeout_s, retries=budget.tool_retries
                    ) as tools:
                        context.tools = tools
                        await self._invoke(graph_input, context, run_id, outcome)
        except TimeoutError:
            outcome.failure = RunFailed("run_timeout", f"The run took longer than {budget.run_timeout_s:g} s.")
        except ToolsUnavailable as error:
            outcome.failure = RunFailed("tools_unavailable", str(error))
        except (LLMError, RunFailed) as error:
            outcome.failure = error
        except Exception as error:
            _log.exception("run %s failed", run_id)
            outcome.failure = RunFailed("internal", f"{type(error).__name__}: {error}")
        if outcome.failure is not None:
            code = getattr(outcome.failure, "code", "internal")
            problem = RunError(
                node="run", code=code, message=str(outcome.failure)[:1000], recovered=False, at=utc_now()
            )
            context.meter.errors.append(problem)
            await context.events.error(problem)
            outcome.state = await self._last_state(config, run_id)
        # The state also has what the tools reported before a restart or a review.
        outcome.versions = {**(outcome.state.get("versions") or {}), **context.versions}
        outcome.latency_ms = (time.perf_counter() - started) * 1000
        return outcome

    async def _last_state(self, config: ExperimentConfig, run_id: str) -> dict[str, Any]:
        """What a failed run had found before it failed. Its searches still count in the retrieval metrics."""
        if self._checkpointer is None:
            return {}
        try:
            thread = {"configurable": {"thread_id": run_id}}
            snapshot = await build_graph(config, self._checkpointer).aget_state(thread)
        except Exception:
            _log.warning("the state of run %s could not be read", run_id, exc_info=True)
            return {}
        return {key: value for key, value in snapshot.values.items() if key != "report"}

    async def _invoke(self, graph_input: Any, context: RunContext, run_id: str, outcome: Outcome) -> None:
        budget = context.config.budget
        graph = build_graph(context.config, self._checkpointer)
        result = await graph.ainvoke(
            graph_input,
            {
                "configurable": {"thread_id": run_id},
                "max_concurrency": budget.max_parallel,
                # A backstop. The budget ends every loop much earlier.
                "recursion_limit": 20 + 2 * budget.max_llm_calls,
            },
            context=context,
            version="v2",
        )
        outcome.state = dict(result.value)
        outcome.report = outcome.state.get("report")
        outcome.waiting = bool(result.interrupts)


type ManifestBuilder = Callable[[ExperimentConfig, dict[str, str]], RunManifest]


def _model_settings(role: str, endpoint: ModelEndpoint) -> dict[str, str]:
    """Everything in the settings that changes what the model answers. Never the key."""
    return {
        f"{role}.base_url": endpoint.base_url,
        f"{role}.temperature": f"{endpoint.temperature:g}",
        f"{role}.max_output_tokens": str(endpoint.max_output_tokens),
        f"{role}.structured_output": endpoint.structured_output,
        f"{role}.extra_body": json.dumps(endpoint.extra_body, sort_keys=True),
    }


def manifest_builder(settings: Settings, repository: Repository) -> ManifestBuilder:
    """Record what produced a result. Index and graph versions are the ones the tools reported during the run."""

    def build(config: ExperimentConfig, versions: dict[str, str]) -> RunManifest:
        papers = [(p, repository.paper(p)) for p in repository.paper_ids()]
        digest = hashlib.sha256("\n".join(f"{i} {p.pdf_sha256}" for i, p in papers if p).encode()).hexdigest()
        factors = config.factors
        return RunManifest(
            experiment_id=config.experiment_id,
            config_hash=config.config_hash,
            corpus_version=f"{len(papers)}-papers-{digest[:8]}",
            corpus_sha256=digest,
            index_version=versions.get("index_version", "none"),
            graph_version=versions.get("graph_version"),
            llm=settings.llm.model,
            vlm=settings.vlm.model,
            text_embedding=settings.text_embedding_model,
            reranker=settings.reranker_model if factors.rerank else None,
            visual_embedding=settings.visual_embedding_model if factors.multimodal else None,
            prompt_hashes=prompt_hashes(config.prompt_set),
            code_version=code_version(),
            visual_index_version=versions.get("visual_index"),
            chunking=repository.chunking(),
            model_settings={**_model_settings("llm", settings.llm), **_model_settings("vlm", settings.vlm)},
        )

    return build
