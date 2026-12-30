"""The MCP server and client: the advertised contract, errors, retries, and the real HTTP transport."""

from __future__ import annotations

import asyncio
import json
import os
import socket
import sys
from pathlib import Path

import pytest
from fakes import make_backends
from mcp import MCPError

from mari.config import PROJECT_ROOT
from mari.contracts.documents import BBox, DocumentElement, ElementKind, PageRegion
from mari.contracts.mcp_tools import RESOURCES, TOOLS, CheckQuoteInput, ToolErrorCode
from mari.contracts.trace import AgentRole
from mari.mcp_server.client import ToolClient, ToolFailure, ToolsUnavailable
from mari.mcp_server.server import _locate, create_server, tool_error

ROLE = AgentRole.EVIDENCE


@pytest.fixture
def backends(tmp_path):
    return make_backends(tmp_path)


async def failure(client: ToolClient, tool: str, arguments: dict) -> ToolFailure:
    with pytest.raises(ToolFailure) as caught:
        await client.call_raw(ROLE, tool, arguments)
    return caught.value


async def test_the_server_advertises_exactly_the_published_contract(backends):
    published = json.loads((PROJECT_ROOT / "contracts" / "mcp.json").read_text(encoding="utf-8"))
    async with ToolClient(create_server(backends)) as client:
        for tool in published["tools"]:
            offered = client.tools[tool["name"]]
            assert (offered.input_schema, offered.output_schema) == (tool["inputSchema"], tool["outputSchema"])
            assert offered.annotations.read_only_hint
        assert set(client.tools) == set(TOOLS)
        static = {str(r.uri) for r in (await client.raw.list_resources()).resources}
        templates = {t.uri_template for t in (await client.raw.list_resource_templates()).resource_templates}
        assert static | templates == set(RESOURCES)
        assert {p.name for p in (await client.raw.list_prompts()).prompts} == set(published["prompts"])


async def test_every_tool_answers(backends):
    calls = {
        "search_papers": {"query": "x-ray"},
        "search_passages": {"query": "AlphaCXR CheXpert"},
        "get_passage": {"chunk_id": "PMC1-c0001", "neighbours": 1},
        "resolve_entity": {"name": "alphacxr"},
        "query_graph": {"kind": "neighbours", "entity_ids": ["dataset:chexpert"]},
        "search_visuals": {"query": "architecture"},
        "get_visual": {"element_id": "PMC1-fig-1"},
        "check_quote": {"paper_id": "PMC1", "quote": "an F1 score of 0.81"},
    }
    assert set(calls) == set(TOOLS)
    async with ToolClient(create_server(backends)) as client:
        answers = {name: (await client.call_raw(ROLE, name, a)).output for name, a in calls.items()}
    assert answers["search_papers"].total == 2
    assert answers["search_passages"].results[0].chunk.chunk_id == "PMC1-c0001"
    assert len(answers["get_passage"].chunks) == 3
    assert answers["resolve_entity"].matches[0].entity.entity_id == "model:alphacxr"
    assert answers["query_graph"].evidence
    assert answers["get_visual"].image_uri == "visual://PMC1-fig-1"
    assert answers["check_quote"].element_ids == ["PMC1-p002-b001"]


def test_a_quote_may_run_over_a_page_break():
    def element(n, text, kind=ElementKind.PARAGRAPH, page=1, continues=False):
        return DocumentElement(
            element_id=f"PMC1-p{page:03d}-b{n:03d}",
            paper_id="PMC1",
            kind=kind,
            order=n,
            region=PageRegion(page=page, bbox=BBox(x0=0.1, y0=0.1, x1=0.9, y1=0.2)),
            text=text,
            continues_previous=continues,
        )

    elements = [
        element(1, "The model was tested on"),
        element(2, "Running header", ElementKind.FURNITURE, page=2),
        element(3, "two public datasets.", page=2, continues=True),
        element(4, "It was fast.", page=2),
    ]
    both = ["PMC1-p001-b001", "PMC1-p002-b003"]
    assert _locate("tested on two public datasets.", elements) == {"found": True, "element_ids": both}
    whole = _locate("The model was tested on two public datasets.\nIt was fast.", elements)
    assert whole == {"found": True, "element_ids": [*both, "PMC1-p002-b004"]}
    assert _locate("two public", elements)["element_ids"] == ["PMC1-p002-b003"]
    assert not _locate("tested on three public datasets.", elements)["found"]
    assert not _locate("two public datasets. It was fast.", elements)["found"]


async def test_quotes_are_checked_line_by_line(backends):
    async def found(quote, **more):
        request = CheckQuoteInput(paper_id="PMC1", quote=quote, **more)
        return (await client.call(ROLE, "check_quote", request)).output.found

    async with ToolClient(create_server(backends)) as client:
        assert await found(
            "AlphaCXR was trained on MIMIC-CXR with 227,827 studies.\nAlphaCXR reached an F1 score of 0.81"
        )
        assert not await found("AlphaCXR was trained on MIMIC-CXR\nAlphaCXR reached an F1 score of 0.91")
        assert not await found("an F1 score of 0.81", element_id="PMC1-p001-b001")
        assert await found("Architecture of AlphaCXR")
        assert (await failure(client, "check_quote", {"paper_id": "PMC9", "quote": "x"})).code == "NOT_FOUND"


async def test_resources(backends):
    async with ToolClient(create_server(backends)) as client:
        paper = json.loads((await client.raw.read_resource("paper://PMC1")).contents[0].text)
        assert (paper["pages"], paper["figures"]) == (3, 1)
        page = (await client.raw.read_resource("paper://PMC1/page/2")).contents[0].text
        assert "0.81" in page and "Fig. 1" in page
        image = (await client.raw.read_resource("visual://PMC1-fig-1")).contents[0]
        assert image.mime_type == "image/png" and image.blob
        assert "TRAINED_ON" in (await client.raw.read_resource("graph://schema")).contents[0].text
        for uri in ("paper://PMC9", "paper://PMC1/page/0", "visual://PMC1-fig-9"):
            with pytest.raises(MCPError):
                await client.raw.read_resource(uri)


@pytest.mark.parametrize(
    ("tool", "arguments", "code"),
    [
        ("search_passages", {"query": ""}, "INVALID_ARGUMENT"),
        ("search_passages", {"query": "x", "limit": 3}, "INVALID_ARGUMENT"),
        ("query_graph", {"kind": "paths_between", "entity_ids": ["model:a"]}, "INVALID_ARGUMENT"),
        ("get_passage", {"chunk_id": "PMC1-c9999"}, "NOT_FOUND"),
        ("get_visual", {"element_id": "PMC1-p001-b001"}, "NOT_FOUND"),
        ("no_such_tool", {}, "INVALID_ARGUMENT"),
    ],
)
async def test_the_callers_mistakes_are_not_retried(backends, tool, arguments, code):
    async with ToolClient(create_server(backends), backoff_s=0) as client:
        error = await failure(client, tool, arguments)
    assert (error.code, error.record.attempts, error.record.ok) == (code, 1, False)


async def test_temporary_failures_are_retried_and_counted(backends):
    faults = [ToolErrorCode.UNAVAILABLE, ToolErrorCode.TIMEOUT]

    async def before(_tool):
        if faults:
            raise tool_error(faults.pop(), "injected")

    async with ToolClient(create_server(backends, before), backoff_s=0) as client:
        result = await client.call_raw(ROLE, "search_papers", {})
        assert (result.record.ok, result.record.attempts) == (True, 3)
        faults += [ToolErrorCode.UNAVAILABLE] * 3
        assert (await failure(client, "search_papers", {})).record.attempts == 3


async def test_a_crash_is_not_retried_and_does_not_leak_details(backends):
    def crash():
        raise RuntimeError("password=hunter2")

    backends.passages.fail = crash
    async with ToolClient(create_server(backends), backoff_s=0) as client:
        error = await failure(client, "search_passages", {"query": "x"})
    assert (error.code, error.record.attempts) == ("INTERNAL", 1)
    assert "hunter2" not in str(error)


async def test_the_message_of_an_unready_index_reaches_the_user(backends):
    class IndexNotReady(ConnectionError):
        __module__ = "mari.retrieval.errors"

    errors = [IndexNotReady("Build it first."), ConnectionError("10.0.0.1 refused"), ValueError("no reranker")]

    def fail():
        raise errors.pop(0)

    backends.passages.fail = fail
    async with ToolClient(create_server(backends), retries=0) as client:
        found = [await failure(client, "search_passages", {"query": "x"}) for _ in range(3)]
    assert [e.code for e in found] == ["UNAVAILABLE", "UNAVAILABLE", "INVALID_ARGUMENT"]
    assert "Build it first." in str(found[0]) and "10.0.0.1" not in str(found[1])


async def test_a_tool_that_hangs_becomes_a_timeout(backends):
    async def before(_tool):
        await asyncio.sleep(30)

    async with ToolClient(create_server(backends, before), timeout_s=0.1, retries=1, backoff_s=0) as client:
        error = await failure(client, "search_papers", {})
    assert (error.code, error.record.attempts) == ("TIMEOUT", 2)


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


_SERVER = """
import sys, tempfile
from pathlib import Path
from fakes import make_backends
from mari.mcp_server.server import create_server, serve
from mari.runtime import run
with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as root:
    run(serve(create_server(make_backends(Path(root))), sys.argv[1]))
"""


async def _start(url: str) -> asyncio.subprocess.Process:
    """A separate process, as in real use."""
    environment = {**os.environ, "PYTHONPATH": str(Path(__file__).parents[1])}
    process = await asyncio.create_subprocess_exec(sys.executable, "-c", _SERVER, url, env=environment)
    port = int(url.split(":")[2].split("/")[0])
    async with asyncio.timeout(30):
        while True:
            try:
                _, writer = await asyncio.open_connection("127.0.0.1", port)
                writer.close()
                return process
            except OSError:
                await asyncio.sleep(0.1)


async def _stop(process: asyncio.subprocess.Process) -> None:
    process.kill()
    await process.wait()


async def test_over_http_and_after_a_server_restart():
    url = f"http://127.0.0.1:{_free_port()}/mcp"
    with pytest.raises(ToolsUnavailable, match="Is it running"):
        async with ToolClient(url, timeout_s=5):
            pass

    server = await _start(url)
    async with ToolClient(url, timeout_s=5, retries=1, backoff_s=0.1) as client:
        answers = await asyncio.gather(*(client.call_raw(ROLE, "search_papers", {}) for _ in range(5)))
        assert {a.output.total for a in answers} == {2}
        assert (await failure(client, "get_passage", {"chunk_id": "PMC1-c9999"})).code == "NOT_FOUND"

        await _stop(server)
        assert (await failure(client, "search_papers", {})).code == "UNAVAILABLE"
        server = await _start(url)
        assert (await client.call_raw(ROLE, "search_papers", {})).output.total == 2
    await _stop(server)
