"""What a run carries besides its state: the model, the tools, the limits and the event sink."""

from __future__ import annotations

import hashlib
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from pydantic import BaseModel

from ..contracts.agents import ResearchPlan
from ..contracts.base import Contract, utc_now
from ..contracts.documents import DocumentElement
from ..contracts.evidence import VisualInterpretation
from ..contracts.experiment import Budget, ExperimentConfig
from ..contracts.trace import AgentRole, LLMUsage, RunError, ToolCallRecord
from ..mcp_server.client import ToolClient, ToolFailure
from ..prompts import Prompt, load_prompt
from ..providers.llm import ChatModel, ChatRequest, LLMError

StepState = Literal["started", "finished", "retrying", "failed"]


class VisualReading(Protocol):
    """What ``mari.multimodal.VisualReadingResult`` provides."""

    @property
    def interpretation(self) -> VisualInterpretation: ...

    @property
    def answerable(self) -> bool: ...

    @property
    def usage(self) -> list[LLMUsage]: ...


class VisualReader(Protocol):
    """``VisualInterpreter`` that also reports the cost and whether the image answers the question."""

    async def read(self, element: DocumentElement, question: str | None = None) -> VisualReading: ...


class EventSink(Protocol):
    async def plan(self, plan: ResearchPlan) -> None: ...

    async def step(
        self, role: AgentRole, node: str, state: StepState, sub_question_id: str | None, message: str
    ) -> None: ...

    async def tool(self, call: ToolCallRecord) -> None: ...

    async def error(self, error: RunError) -> None: ...


class NoEvents:
    async def plan(self, plan: ResearchPlan) -> None: ...

    async def step(
        self, role: AgentRole, node: str, state: StepState, sub_question_id: str | None, message: str
    ) -> None: ...

    async def tool(self, call: ToolCallRecord) -> None: ...

    async def error(self, error: RunError) -> None: ...


class BudgetExceeded(RuntimeError):
    def __init__(self, what: str) -> None:
        super().__init__(f"the run reached its limit of {what}")
        self.what = what


class RunFailed(RuntimeError):
    """The run cannot give an honest answer. This is different from an abstention, which is a result."""

    def __init__(self, code: str, message: str, usage: list[LLMUsage] | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.usage = usage or []


# Held back for writing and checking the answer, so that a long search cannot use everything up. The same amounts are
# held back in every condition, also where nothing is verified: otherwise E5 could search more than E6.
_RESERVED_LLM_CALLS = 6
_RESERVED_TOOL_CALLS = 14
_RESERVED_TOKENS = 60_000
#: Figures and tables read in one run, for each part a question may have. The same in every setup.
_READINGS_PER_PART = 2
_READING_PROMPTS = ("visual_figure", "visual_table")


class Meter:
    """Counts what a run spends and refuses what goes over the budget. Shared by parallel branches."""

    def __init__(
        self,
        budget: Budget,
        usage: list[LLMUsage] | None = None,
        tool_calls: list[ToolCallRecord] | None = None,
        errors: list[RunError] | None = None,
        spent_s: float = 0,
    ) -> None:
        self.spent_s = spent_s  # by an earlier part of the same run
        self.budget = budget
        self.usage = list(usage or [])
        self.tool_calls = list(tool_calls or [])
        self.errors = list(errors or [])
        self._llm_calls = sum(u.attempts for u in self.usage)
        self._tool_calls = len(self.tool_calls)
        self._max_llm, self._max_tools, self._max_tokens = (
            budget.max_llm_calls,
            budget.max_tool_calls,
            budget.max_total_tokens,
        )
        self._held_llm = min(_RESERVED_LLM_CALLS, budget.max_llm_calls // 3)
        self._held_tools = min(_RESERVED_TOOL_CALLS, budget.max_tool_calls // 3)
        self._held_tokens = min(_RESERVED_TOKENS, budget.max_total_tokens // 3)
        self._started = time.perf_counter() - spent_s
        self._readings = sum(u.prompt_name in _READING_PROMPTS for u in self.usage)
        #: How the readings of figures and tables ended: None for a success, otherwise the error code.
        self.reading_results: list[str | None] = []

    @property
    def tokens(self) -> int:
        return sum(u.input_tokens + u.output_tokens for u in self.usage)

    def grant_review(self) -> None:
        """A person who asks for another revision also grants what it costs."""
        self._max_llm = max(self._max_llm, self._llm_calls) + self._held_llm
        self._max_tools = max(self._max_tools, self._tool_calls) + self._held_tools
        self._max_tokens = max(self._max_tokens, self.tokens) + self._held_tokens

    def _limit(self, *, gathering: bool, llm: bool) -> str | None:
        held = 1 if gathering else 0
        if llm and self._llm_calls >= self._max_llm - held * self._held_llm:
            return "model calls"
        if llm and self.tokens >= self._max_tokens - held * self._held_tokens:
            return "tokens"
        if not llm and self._tool_calls >= self._max_tools - held * self._held_tools:
            return "tool calls"
        if gathering and time.perf_counter() - self._started > self.budget.run_timeout_s * 2 / 3:
            return "time"
        return None

    def start_llm(self, *, gathering: bool) -> None:
        if limit := self._limit(gathering=gathering, llm=True):
            raise BudgetExceeded(limit)
        self._llm_calls += 1

    def start_reading(self) -> None:
        if self._readings >= self.budget.max_subquestions * _READINGS_PER_PART:
            raise BudgetExceeded("figure and table readings")
        self.start_llm(gathering=True)
        self._readings += 1

    def end_llm(self, usage: list[LLMUsage]) -> None:
        self.usage += usage
        self._llm_calls += max(0, sum(u.attempts for u in usage) - 1)

    def start_tool(self, *, gathering: bool) -> None:
        if limit := self._limit(gathering=gathering, llm=False):
            raise BudgetExceeded(limit)
        self._tool_calls += 1

    def can_gather(self) -> bool:
        return not (self._limit(gathering=True, llm=True) or self._limit(gathering=True, llm=False))

    def left(self) -> str:
        """For the single agent, which has to plan its own work."""
        calls = max(0, self._max_llm - self._held_llm - self._llm_calls)
        tools = max(0, self._max_tools - self._held_tools - self._tool_calls)
        return f"{calls} steps and {tools} tool calls"


@dataclass
class RunContext:
    config: ExperimentConfig
    llm: ChatModel
    meter: Meter
    tools: ToolClient | None = None
    visuals: VisualReader | None = None
    events: EventSink = field(default_factory=NoEvents)
    #: Index and graph versions reported by the tools, for the manifest.
    versions: dict[str, str] = field(default_factory=dict)


_SPLIT = "\n---USER---\n"
_PERSONA = "single_agent"


def _split(prompt: Prompt) -> tuple[Prompt, Prompt]:
    system, _, user = prompt.text.partition(_SPLIT)
    return Prompt(prompt.name, system), Prompt(prompt.name, user)


class Scope:
    """The view one node has of the run. It remembers what the node spent, so the node can return it as state."""

    def __init__(self, context: RunContext, role: AgentRole, node: str) -> None:
        self.context = context
        self.role = role
        self.node = node
        self.message = ""
        self.usage: list[LLMUsage] = []
        self.tool_calls: list[ToolCallRecord] = []
        self.errors: list[RunError] = []

    @property
    def config(self) -> ExperimentConfig:
        return self.context.config

    @property
    def meter(self) -> Meter:
        return self.context.meter

    def trace(self) -> dict[str, Any]:
        return {
            "usage": self.usage,
            "tool_calls": self.tool_calls,
            "errors": self.errors,
            "versions": dict(self.context.versions),
        }

    async def ask[T: BaseModel](
        self, prompt_name: str, output: type[T], *, gathering: bool = False, **values: str
    ) -> T:
        """Fill a prompt and return the model's validated answer. Everything is counted, also when it fails."""
        prompt = load_prompt(prompt_name, self.config.prompt_set)
        system, user = _split(prompt)
        text, sha = system.text, prompt.sha
        if self.role is AgentRole.SINGLE and prompt_name != _PERSONA:
            # The single agent stays one agent while it writes and checks: its own instructions come first.
            persona = load_prompt(_PERSONA, self.config.prompt_set)
            text = f"{_split(persona)[0].text}\n\n{text}"
            sha = hashlib.sha256((persona.sha + prompt.sha).encode()).hexdigest()[:16]
        request = ChatRequest(self.role, prompt_name, sha, text, user.render(**values))
        self.meter.start_llm(gathering=gathering)
        try:
            answer, usage = await self.context.llm.structured(request, output)
        except LLMError as error:
            self._spent(error.usage)
            raise
        self._spent([usage])
        return answer

    async def look(self, element: DocumentElement, question: str) -> VisualReading:
        """Let the vision model read one figure or table."""
        if self.context.visuals is None:
            self.meter.reading_results.append("no_vision_model")
            raise LLMError("no_vision_model", "no vision model is configured")
        self.meter.start_reading()
        try:
            reading = await self.context.visuals.read(element, question)
        except LLMError as error:
            self.meter.reading_results.append(error.code)
            self._spent(error.usage)
            raise
        self.meter.reading_results.append(None)
        self._spent([u.model_copy(update={"role": self.role}) for u in reading.usage])
        if not reading.usage:
            await self.note("cached_reading", f"{element.element_id} was read earlier, so this run did not pay for it")
        return reading

    def _spent(self, usage: list[LLMUsage]) -> None:
        self.usage += usage
        self.meter.end_llm(usage)

    async def tool(self, name: str, request: Contract | dict[str, Any], *, gathering: bool = True) -> Any:
        """Call an MCP tool. Raises ``ToolFailure`` after the retries, or ``BudgetExceeded``."""
        if self.context.tools is None:
            raise RunFailed("no_tools", "this run has no connection to the tools")
        self.meter.start_tool(gathering=gathering)
        try:
            if isinstance(request, Contract):
                result = await self.context.tools.call(self.role, name, request)
            else:
                result = await self.context.tools.call_raw(self.role, name, request)
        except ToolFailure as failure:
            await self._called(failure.record)
            raise
        await self._called(result.record)
        for key in ("index_version", "graph_version"):
            if version := getattr(result.output, key, None):
                self.context.versions["visual_index" if name == "search_visuals" else key] = version
        return result.output

    async def _called(self, record: ToolCallRecord) -> None:
        self.tool_calls.append(record)
        self.meter.tool_calls.append(record)
        await self.context.events.tool(record)

    async def try_tool(self, name: str, request: Contract, *, gathering: bool = True) -> Any | None:
        """Like ``tool``, but a failure is recorded and gives None, so that the agent can work with the rest."""
        try:
            return await self.tool(name, request, gathering=gathering)
        except ToolFailure as failure:
            await self.note(f"tool_{failure.code.value.lower()}", f"{name}: {failure}")
        except BudgetExceeded as limit:
            await self.note("budget", str(limit))
        return None

    async def note(self, code: str, message: str, *, recovered: bool = True) -> None:
        """Record a problem. The same limit is reported once for each node, not once for each refused call."""
        if code == "budget" and any(e.code == code and e.message == message for e in self.errors):
            return
        error = RunError(node=self.node, code=code, message=message[:1000], recovered=recovered, at=utc_now())
        self.errors.append(error)
        self.meter.errors.append(error)
        await self.context.events.error(error)


type NodeBody = Callable[[Any, Scope], Awaitable[dict[str, Any]]]


#: Another attempt cannot help: the account or its key is the problem.
FATAL_LLM_CODES = frozenset({"no_api_key", "http_401", "http_402", "http_403"})


def is_fatal(error: BaseException) -> bool:
    return isinstance(error, RunFailed) or (isinstance(error, LLMError) and error.code in FATAL_LLM_CODES)


def is_transient(error: BaseException) -> bool:
    return isinstance(error, LLMError) and (
        error.code in {"timeout", "unavailable", "empty_response", "http_429"} or error.code.startswith("http_5")
    )
