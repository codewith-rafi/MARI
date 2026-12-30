"""The LangGraph workflow. It decides which agent works next; the agents never call each other.

    planner -> coordinate => evidence (parallel) -> coordinate => multimodal (parallel) -> coordinate
            -> synthesis -> verification -> synthesis (rejected claims only) -> ... -> assemble -> review

The factors of the experiment switch parts off: E0 starts at synthesis, verification exists only in E6 and S1, and S1
replaces the planner, evidence and multimodal agents with one agent that repeats a single node.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Annotated, Any, Literal

from langgraph.errors import NodeError
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime
from langgraph.types import Command, RetryPolicy, Send, interrupt

from ..contracts.agents import (
    DraftReport,
    EvidenceFindings,
    HumanReview,
    MultimodalFindings,
    ResearchState,
    ReviewAction,
    VerificationResult,
    append,
    merge_by_key,
)
from ..contracts.base import ClaimId, EvidenceId
from ..contracts.experiment import ExperimentConfig, Orchestration, RetrievalFactor
from ..contracts.report import ClaimVerdict
from ..contracts.trace import AgentRole
from .context import NodeBody, RunContext, Scope, is_fatal, is_transient
from .evidence import gather_evidence
from .multimodal import interpret_visuals, wants_visuals
from .planner import plan, single_question_plan
from .report import assemble
from .single import agent_step
from .synthesis import SEARCH_FAILED, apply_edits, keep_verdicts, remove_claims, revise_draft, write_draft
from .verification import record, unchecked, verify

_R = AgentRole


class WorkflowState(ResearchState, total=False):
    """The shared state plus what only this workflow needs."""

    agent_log: Annotated[list[str], append]
    agent_latest: EvidenceFindings | None
    agent_done: bool

    #: Parts of the question beyond the limit of the plan.
    not_searched: list[str]
    #: Stop after the first draft, which several conditions then share.
    draft_only: bool
    first_draft: DraftReport
    first_verification: VerificationResult | None
    last_verdicts: Annotated[dict[ClaimId, ClaimVerdict], merge_by_key]
    quotes: Annotated[dict[EvidenceId, bool], merge_by_key]
    removed_in_review: int
    #: Index and graph versions the tools reported. Kept here so that a restart or a review does not lose them.
    versions: Annotated[dict[str, str], merge_by_key]


def _sub_question_id(state: Any) -> str | None:
    task = state.get("sub_question")
    return task.sub_question_id if task is not None else None


def _node(role: AgentRole, name: str, body: NodeBody) -> Callable[..., Awaitable[Any]]:
    """Add events and usage records to the body of a node."""

    async def run(state, runtime: Runtime[RunContext]) -> Any:
        context, info = runtime.context, runtime.execution_info
        scope = Scope(context, role, name)
        again = info is not None and info.node_attempt > 1
        key = _sub_question_id(state)
        await context.events.step(role, name, "retrying" if again else "started", key, "")
        update = await body(state, scope)
        if "plan" in update:
            await context.events.plan(update["plan"])
        await context.events.step(role, name, "finished", key, scope.message[:1].upper() + scope.message[1:])
        return {**update, **scope.trace()}

    return run


def _fallback(
    role: AgentRole,
    name: str,
    recover: Callable[[Any, BaseException], dict[str, Any] | None],
    then: str | Callable[[Any], str],
) -> Callable[..., Awaitable[Any]]:
    """What a node leaves behind when it failed for good. Without a usable result the run fails.

    LangGraph does not follow the edges of a node that failed, so the fallback names the next node itself.
    """

    async def run(state, error: NodeError, runtime: Runtime[RunContext]) -> Any:
        scope = Scope(runtime.context, role, name)
        update = None if is_fatal(error.error) else recover(state, error.error)
        code = getattr(error.error, "code", None) or type(error.error).__name__
        await runtime.context.events.step(role, name, "failed", _sub_question_id(state), str(error.error)[:300])
        if update is None:
            raise error.error
        await scope.note(str(code), str(error.error))
        if "plan" in update:
            await runtime.context.events.plan(update["plan"])
        following = then if isinstance(then, str) else then({**state, **update})
        return Command(update={**update, **scope.trace()}, goto=following)

    return run


# --- Fallbacks -------------------------------------------------------------------------------------------------------


def _plan_without_model(state: Any, _: BaseException) -> dict[str, Any]:
    return {
        "plan": single_question_plan(state["question"], "The planner failed, so the question is searched as it is.")
    }


def _no_evidence(task: Any, error: BaseException) -> dict[str, Any]:
    key = task["sub_question"].sub_question_id
    previous: EvidenceFindings | None = task.get("previous")
    base = previous or EvidenceFindings(sub_question_id=key, sufficient=False)
    failed = base.model_copy(update={"sufficient": False, "missing": SEARCH_FAILED})
    return {"findings": {key: failed}}


def _no_visuals(task: Any, error: BaseException) -> dict[str, Any]:
    key = task["sub_question"].sub_question_id
    return {"visual_findings": {key: MultimodalFindings(sub_question_id=key)}}


def _keep_draft(state: Any, error: BaseException) -> dict[str, Any] | None:
    """A failed rewrite keeps the earlier draft. A failed first draft leaves nothing to show."""
    if state.get("draft") is None:
        return None
    return {"revision": state.get("revision", 0) + 1, "review": None}


def _leave_unchecked(state: Any, error: BaseException) -> dict[str, Any]:
    return record(state, unchecked(state["draft"], state.get("verification")))


def _stop_searching(state: Any, error: BaseException) -> dict[str, Any] | None:
    """What was kept can still be written up. Without any of it, the run failed: it did not find an absence."""
    found = [*(state.get("findings") or {}).values(), *(state.get("visual_findings") or {}).values()]
    return {"agent_done": True} if any(f.evidence for f in found) else None


# --- Routing ---------------------------------------------------------------------------------------------------------


def _start(state: WorkflowState) -> str:
    factors = state["config"].factors
    if state.get("draft") is not None:
        return _after_synthesis(state)  # it continues from a draft that was written before
    if factors.retrieval is RetrievalFactor.NONE:
        return "synthesis"
    return "agent" if factors.orchestration is Orchestration.SINGLE_AGENT else "planner"


def _task(state: WorkflowState, node: str, number: int) -> Send:
    sub_question = state["plan"].sub_questions[number]
    findings = state.get("findings") or {}
    found = findings.get(sub_question.sub_question_id)
    return Send(
        node,
        {
            "run_id": state["run_id"],
            "config": state["config"],
            "sub_question": sub_question,
            "visual_candidates": found.visual_candidates if found else [],
            "paper_ids": state.get("paper_ids"),
            "previous": found,
            "dependencies": [findings[d] for d in sub_question.depends_on if d in findings],
        },
    )


async def coordinate(
    state: WorkflowState, runtime: Runtime[RunContext]
) -> Command[Literal["evidence", "multimodal", "synthesis"]]:
    """Send out the next group of parallel work. This is ordinary code: a model call would add cost, not judgement."""
    questions = state["plan"].sub_questions
    findings = state.get("findings") or {}
    numbers = range(len(questions))

    # Sub-questions whose dependencies are answered. Independent ones all start at once.
    waiting = [n for n in numbers if questions[n].sub_question_id not in findings]
    if ready := [n for n in waiting if all(d in findings for d in questions[n].depends_on)]:
        return Command(
            update={"evidence_round": max(1, state.get("evidence_round", 0))},
            goto=[_task(state, "evidence", n) for n in ready],
        )

    # Another search for what is still missing, while rounds and budget last.
    current = state.get("evidence_round", 1)
    if current < state["config"].budget.max_evidence_rounds and runtime.context.meter.can_gather():
        short = [n for n in numbers if not findings[questions[n].sub_question_id].sufficient]
        if short:
            return Command(update={"evidence_round": current + 1}, goto=[_task(state, "evidence", n) for n in short])

    if state["config"].factors.multimodal and not state.get("visual_findings"):
        visual = [
            n for n in numbers if wants_visuals(questions[n], findings[questions[n].sub_question_id].visual_candidates)
        ]
        if visual:
            # No round is started after this one, whatever the figures show.
            return Command(
                update={"evidence_round": state["config"].budget.max_evidence_rounds},
                goto=[_task(state, "multimodal", n) for n in visual],
            )
    return Command(goto="synthesis")


async def _synthesise(state: Any, scope: Scope) -> dict[str, Any]:
    return await (write_draft if state.get("draft") is None else revise_draft)(state, scope)


def _after_synthesis(state: WorkflowState) -> str:
    draft = state["draft"]
    if state.get("draft_only"):
        return END
    checked = state["config"].factors.verification and draft.claims and not draft.abstain
    return "verification" if checked else "assemble"


def _after_verification(state: WorkflowState) -> str:
    return "synthesis" if state["verification"].revise else "assemble"


def _after_assemble(state: WorkflowState) -> str:
    return "review" if state.get("require_review") and state.get("review") is None else END


async def review(state: WorkflowState, runtime: Runtime[RunContext]) -> Command[Literal["synthesis", "verification"]]:
    """Wait for a person. LangGraph runs this node again from the start on resume, so nothing happens before that."""
    answer = HumanReview.model_validate(interrupt({"run_id": state["run_id"], "ask": "approve, revise or reject"}))
    report = state["report"]
    if answer.action is ReviewAction.REJECT:
        return Command(update={"review": answer}, goto=END)  # the report stays, as a draft that nobody approved

    # The person saw the report, so claims that were left out of it do not come back through an approval.
    shown = {c.claim_id for c in report.claims}
    draft = remove_claims(state["draft"], {c.claim_id for c in state["draft"].claims} - shown)
    before = len(draft.claims)
    draft, changed = apply_edits(draft, answer.edits)
    removed = (state.get("removed_in_review") or 0) + before - len(draft.claims)
    update = {
        "review": answer,
        "draft": draft,
        "removed_in_review": removed,
        **keep_verdicts(state.get("verification"), draft, changed),
    }
    if answer.action is ReviewAction.REVISE:
        return Command(update=update, goto="synthesis")
    check = changed and state["config"].factors.verification
    return Command(update=update, goto="verification" if check else "assemble")


def build_graph(config: ExperimentConfig, checkpointer: Any = None) -> CompiledStateGraph:
    """Compile the workflow for one condition. Its limits come from the budget of that condition."""
    timeout = config.budget.node_timeout_s
    single = config.factors.orchestration is Orchestration.SINGLE_AGENT
    # A connection problem is worth one more attempt. Agents that already did useful work keep it instead.
    retry = RetryPolicy(max_attempts=2, initial_interval=1.0, retry_on=is_transient)
    graph = StateGraph(WorkflowState, context_schema=RunContext)

    def add(
        name: str,
        role: AgentRole,
        body: NodeBody,
        recover: Callable[[Any, BaseException], dict[str, Any] | None] | None = None,
        then: str | Callable[[Any], str] = "",
        *,
        retries: bool = False,
    ) -> None:
        role = _R.SINGLE if single and role is not _R.SYSTEM else role
        graph.add_node(
            name,
            _node(role, name, body),
            timeout=timeout,
            retry_policy=retry if retries else None,
            error_handler=_fallback(role, name, recover, then) if recover else None,
        )

    if single:
        # It retries the model itself, so that a repeated step does not repeat its searches.
        add("agent", _R.SINGLE, agent_step, _stop_searching, "synthesis")
        graph.add_conditional_edges(
            "agent", lambda s: "synthesis" if s.get("agent_done") else "agent", ["agent", "synthesis"]
        )
    elif config.factors.retrieval is not RetrievalFactor.NONE:
        add("planner", _R.PLANNER, plan, _plan_without_model, "coordinate", retries=True)
        graph.add_node("coordinate", coordinate)
        add("evidence", _R.EVIDENCE, gather_evidence, _no_evidence, "coordinate")
        add("multimodal", _R.MULTIMODAL, interpret_visuals, _no_visuals, "coordinate")
        graph.add_edge("planner", "coordinate")
        graph.add_edge("evidence", "coordinate")
        graph.add_edge("multimodal", "coordinate")
    add("synthesis", _R.SYNTHESIS, _synthesise, _keep_draft, _after_synthesis, retries=True)
    add("verification", _R.VERIFICATION, verify, _leave_unchecked, _after_verification)
    add("assemble", _R.SYSTEM, assemble)
    graph.add_node("review", review, destinations=("synthesis", "verification", "assemble", END))

    first = [n for n in ("planner", "agent") if n in graph.nodes] or ["synthesis"]
    graph.add_conditional_edges(START, _start, [*first, "verification", "assemble"])
    graph.add_conditional_edges("synthesis", _after_synthesis, ["verification", "assemble", END])
    graph.add_conditional_edges("verification", _after_verification, ["synthesis", "assemble"])
    graph.add_conditional_edges("assemble", _after_assemble, ["review", END])
    return graph.compile(checkpointer=checkpointer)
