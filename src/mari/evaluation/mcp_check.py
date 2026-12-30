"""Tests MCP as what it is: the layer between the agents and the tools. Answer quality plays no part here.

Normal calls go to the running server over HTTP. Faults are injected into a second server inside this program, so the
real one is never disturbed. Both are called through the agents' own client, whose retry logic is part of the test.
"""

from __future__ import annotations

import random
import statistics
import time
from collections import defaultdict
from collections.abc import Sequence
from typing import Any

from pydantic import Field

from ..contracts.base import Contract, UtcDatetime, utc_now
from ..contracts.documents import VISUAL_KINDS
from ..contracts.graph import GraphQueryKind
from ..contracts.mcp_tools import PROMPTS, RESOURCES, TOOLS, McpEvaluationCase, ToolErrorCode
from ..contracts.trace import AgentRole, ToolCallRecord
from ..db.repository import Repository
from ..mcp_server.client import ToolClient, ToolFailure
from ..mcp_server.server import Backends, ToolHandlers, create_server, tool_error
from ..storage import PaperFiles

_NO_PAPER = "PMC0"
#: Tools that only read the database, so that the time added by MCP is not lost in the time of a search.
_LIGHT_TOOLS = ("search_papers", "get_passage", "get_visual", "check_quote")


class CaseResult(Contract):
    case: McpEvaluationCase
    passed: bool
    detail: str = ""
    record: ToolCallRecord


class FaultResult(Contract):
    name: str
    fault: ToolErrorCode
    failing_attempts: int
    expected_attempts: int
    should_recover: bool
    attempts: int
    recovered: bool

    @property
    def passed(self) -> bool:
        return self.recovered == self.should_recover and self.attempts == self.expected_attempts


class Overhead(Contract):
    """Median time of the same calls in milliseconds."""

    tool: str
    calls: int
    direct_ms: float
    in_memory_ms: float
    http_ms: float | None = None


class McpReport(Contract):
    server: str
    checked_at: UtcDatetime
    discovery: dict[str, bool]
    cases: list[CaseResult]
    faults: list[FaultResult]
    overhead: list[Overhead]
    skipped: list[str] = Field(default=[], description="Tools that could not be tested, with the reason.")


def make_cases(repository: Repository, per_tool: int = 10, seed: int = 0) -> list[McpEvaluationCase]:
    """Valid calls with arguments drawn from the corpus, and calls that must be refused in a certain way."""
    rng = random.Random(seed)
    papers = repository.paper_ids()
    if not papers:
        raise ValueError("no papers have been ingested")
    cases: list[McpEvaluationCase] = []

    def add(tool: str, arguments: dict[str, Any], error: ToolErrorCode | None = None) -> None:
        number = sum(case.tool == tool for case in cases) + 1
        cases.append(
            McpEvaluationCase(case_id=f"{tool}-{number:02d}", tool=tool, arguments=arguments, expect_error=error)
        )

    for paper_id in rng.choices(papers, k=per_tool):
        paper = repository.paper(paper_id)
        assert paper is not None
        word = max(paper.title.split(), key=len).strip(".,:;()")
        add("search_papers", {"query": word, "limit": 5})
        add("search_passages", {"query": paper.title, "top_k": 5, "candidates": 20, "rerank": False})
        add("search_visuals", {"query": paper.title, "top_k": 5})
        add("resolve_entity", {"name": paper.title[:200]})
        add("query_graph", {"kind": GraphQueryKind.NEIGHBOURS.value, "entity_ids": [f"paper:{paper_id.lower()}"]})
        if chunks := repository.chunks(paper_id):
            chunk = rng.choice(chunks)
            add("get_passage", {"chunk_id": chunk.chunk_id, "neighbours": rng.randint(0, 2)})
            add("check_quote", {"paper_id": paper_id, "quote": chunk.text[:300]})
        if visuals := repository.elements(paper_id, kinds=VISUAL_KINDS):
            add("get_visual", {"element_id": rng.choice(visuals).element_id})

    invalid, missing = ToolErrorCode.INVALID_ARGUMENT, ToolErrorCode.NOT_FOUND
    add("search_papers", {"limit": 0}, invalid)
    add("search_passages", {"query": ""}, invalid)
    add("search_passages", {"query": "x", "mode": "magic"}, invalid)
    add("search_passages", {"query": "x", "unknown_argument": 1}, invalid)
    add("get_passage", {"chunk_id": "not a chunk"}, invalid)
    add("get_passage", {"chunk_id": f"{_NO_PAPER}-c0001"}, missing)
    add("resolve_entity", {}, invalid)
    add("query_graph", {"kind": "paths_between", "entity_ids": ["model:x"]}, invalid)
    add("search_visuals", {"query": "x", "top_k": 1000}, invalid)
    add("get_visual", {"element_id": f"{_NO_PAPER}-fig-1"}, missing)
    add("check_quote", {"paper_id": _NO_PAPER, "quote": "x"}, missing)
    add("no_such_tool", {}, invalid)
    return cases


async def check_discovery(client: ToolClient) -> dict[str, bool]:
    """Everything the contract promises is offered, with exactly the promised schemas."""
    found: dict[str, bool] = {}
    for name, contract in TOOLS.items():
        tool = client.tools.get(name)
        found[f"tool {name}: input schema"] = bool(tool) and tool.input_schema == contract.input.model_json_schema()  # type: ignore[union-attr]
        expected = contract.output.model_json_schema(mode="serialization")
        found[f"tool {name}: output schema"] = bool(tool) and tool.output_schema == expected  # type: ignore[union-attr]
    offered = {str(r.uri) for r in (await client.raw.list_resources()).resources}
    offered |= {t.uri_template for t in (await client.raw.list_resource_templates()).resource_templates}
    found |= {f"resource {uri}": uri in offered for uri in RESOURCES}
    prompts = {p.name for p in (await client.raw.list_prompts()).prompts}
    return found | {f"prompt {name}": name in prompts for name in PROMPTS}


async def _call(client: ToolClient, case: McpEvaluationCase) -> CaseResult:
    try:
        result = await client.call_raw(AgentRole.SYSTEM, case.tool, case.arguments)
    except ToolFailure as failure:
        passed = failure.code is case.expect_error
        return CaseResult(case=case, passed=passed, detail="" if passed else str(failure)[:300], record=failure.record)
    detail = "" if case.expect_error is None else f"answered instead of {case.expect_error.value}"
    return CaseResult(case=case, passed=case.expect_error is None, detail=detail, record=result.record)


async def check_faults(backends: Backends, retries: int = 2) -> list[FaultResult]:
    """A temporary fault should be survived, a lasting one reported, and a permanent one not tried again."""
    down, slow, broken = ToolErrorCode.UNAVAILABLE, ToolErrorCode.TIMEOUT, ToolErrorCode.INTERNAL
    plans = [
        ("Unavailable once", down, 1, 2, True),
        ("Unavailable twice", down, 2, 3, True),
        ("Timeout once", slow, 1, 2, True),
        ("Unavailable all the time", down, 99, retries + 1, False),
        ("Internal error", broken, 99, 1, False),
    ]
    results = []
    for name, fault, failing, expected, recover in plans:
        left = failing

        async def before(_: str, fault: ToolErrorCode = fault) -> None:
            nonlocal left
            if left > 0:
                left -= 1
                raise tool_error(fault, "injected by the MCP check")

        async with ToolClient(create_server(backends, before), retries=retries, backoff_s=0.01) as client:
            case = McpEvaluationCase(case_id="fault", tool="search_papers", arguments={"limit": 1}, inject_fault=fault)
            record = (await _call(client, case)).record
        results.append(
            FaultResult(name=name, fault=fault, failing_attempts=failing, expected_attempts=expected,
                        should_recover=recover, attempts=record.attempts, recovered=record.ok)
        )  # fmt: skip
    return results


async def measure_overhead(
    backends: Backends, cases: Sequence[McpEvaluationCase], http: ToolClient | None, repeats: int = 5
) -> list[Overhead]:
    """The same calls straight to the Python code, through MCP in memory, and through MCP over HTTP."""
    times: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    handlers = ToolHandlers(backends)
    light = [case for case in cases if case.tool in _LIGHT_TOOLS and case.expect_error is None]
    async with ToolClient(create_server(backends)) as memory:
        for repeat in range(repeats + 1):  # the first round only fills caches
            for case in light:
                started = time.perf_counter()
                request = TOOLS[case.tool].input.model_validate(case.arguments)
                await getattr(handlers, case.tool)(request)
                measured = {"direct": (time.perf_counter() - started) * 1000}
                for name, client in (("memory", memory), ("http", http)):
                    if client is not None:
                        result = await client.call_raw(AgentRole.SYSTEM, case.tool, case.arguments)
                        measured[name] = result.record.latency_ms
                if repeat:
                    for name, value in measured.items():
                        times[case.tool][name].append(value)
    return [
        Overhead(
            tool=tool,
            calls=len(by["direct"]),
            direct_ms=statistics.median(by["direct"]),
            in_memory_ms=statistics.median(by["memory"]),
            http_ms=statistics.median(by["http"]) if by["http"] else None,
        )
        for tool, by in times.items()
    ]


async def check_mcp(server: Any, repository: Repository, files: PaperFiles, per_tool: int = 10) -> McpReport:
    """``server`` is the address of the running server, or a server object in tests."""
    backends = Backends(repository, files)
    cases = make_cases(repository, per_tool)
    async with ToolClient(server) as client:
        discovery = await check_discovery(client)
        results = [await _call(client, case) for case in cases]
        overhead = await measure_overhead(backends, cases, client if isinstance(server, str) else None)
    down = {
        r.case.tool
        for r in results
        if r.case.expect_error is None and r.record.error_code == ToolErrorCode.UNAVAILABLE.value
    }
    return McpReport(
        server=server if isinstance(server, str) else "in memory",
        checked_at=utc_now(),
        discovery=discovery,
        cases=[r for r in results if r.case.tool not in down],
        faults=await check_faults(backends),
        overhead=overhead,
        skipped=[f"{tool}: its database or index is not running" for tool in sorted(down)],
    )


def _share(results: Sequence[CaseResult]) -> str:
    return f"{sum(r.passed for r in results)} of {len(results)}"


def render_mcp(report: McpReport) -> str:
    valid = [r for r in report.cases if r.case.expect_error is None]
    refused = [r for r in report.cases if r.case.expect_error is not None]
    lines = [
        "# MCP check",
        f"Server: {report.server}. Date: {report.checked_at:%Y-%m-%d %H:%M} UTC. This measures the integration layer, "
        "not the answers.",
        "| Measure | Result |\n|---|---|\n"
        f"| Discovery: tools, resources and prompts as promised | {sum(report.discovery.values())} of "
        f"{len(report.discovery)} |\n"
        f"| Valid calls that succeeded with a valid result | {_share(valid)} |\n"
        f"| Wrong calls refused with the right error | {_share(refused)} |\n"
        f"| Injected faults handled as intended | {sum(f.passed for f in report.faults)} of {len(report.faults)} |",
    ]
    if report.skipped:
        lines.append("Not tested:\n\n" + "\n".join(f"- {text}" for text in report.skipped))
    rows = []
    for tool in TOOLS:
        times = sorted(r.record.latency_ms for r in valid if r.case.tool == tool and r.passed)
        if times:
            p95 = times[min(len(times) - 1, round(0.95 * (len(times) - 1)))]
            rows.append(f"| {tool} | {len(times)} | {statistics.median(times):.1f} | {p95:.1f} |")
    lines.append(
        "## Time of successful calls\n\n| Tool | Calls | Median ms | p95 ms |\n|---|---|---|---|\n" + "\n".join(rows)
    )
    lines.append(
        "## Faults\n\n| Fault | Attempts | Expected | Ended |\n|---|---|---|---|\n"
        + "\n".join(
            f"| {f.name} | {f.attempts} | {f.expected_attempts} | {'recovered' if f.recovered else 'reported'} |"
            for f in report.faults
        )
    )
    lines.append(
        "## Time added by MCP\n\nMedian of the same database calls.\n\n"
        "| Tool | Calls | Python ms | MCP in memory ms | MCP over HTTP ms |\n|---|---|---|---|---|\n"
        + "\n".join(
            f"| {o.tool} | {o.calls} | {o.direct_ms:.2f} | {o.in_memory_ms:.2f} | "
            f"{'not measured' if o.http_ms is None else f'{o.http_ms:.2f}'} |"
            for o in report.overhead
        )
    )
    problems = [f"- {name}" for name, ok in report.discovery.items() if not ok]
    problems += [f"- {r.case.case_id}: {r.detail or r.record.error_code}" for r in report.cases if not r.passed]
    problems += [f"- {f.name}: {f.attempts} attempts" for f in report.faults if not f.passed]
    if problems:
        lines.append("## Problems\n\n" + "\n".join(problems))
    return "\n\n".join(lines) + "\n"
