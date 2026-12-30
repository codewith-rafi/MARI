"""Traces: a local web server takes the place of Phoenix."""

from __future__ import annotations

import threading
from datetime import timedelta
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest

from mari.contracts.api import RunDetail, RunStatus
from mari.contracts.base import utc_now
from mari.contracts.trace import AgentRole, LLMUsage, ToolCallRecord
from mari.tracing import _provider, send_trace


@pytest.fixture
def collector():
    received: list[tuple[str, bytes]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            received.append((self.path, self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(200)
            self.end_headers()

        def log_message(self, *_):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}", received
    server.shutdown()


def finished_run() -> RunDetail:
    now = utc_now()
    usage = LLMUsage(
        call_id="c1",
        role=AgentRole.PLANNER,
        requested_model="m",
        served_model="m-1",
        prompt_name="planner",
        prompt_sha="0" * 64,
        input_tokens=90,
        output_tokens=10,
        latency_ms=1500,
        started_at=now,
    )
    tool = ToolCallRecord(
        call_id="t1",
        role=AgentRole.EVIDENCE,
        tool="search_text",
        arguments={"query": "F1"},
        ok=False,
        error_code="timeout",
        latency_ms=500,
        started_at=now + timedelta(seconds=2),
    )
    return RunDetail(
        run_id="r1",
        question="Which F1 score was reached?",
        experiment_id="E6",
        status=RunStatus.COMPLETED,
        created_at=now,
        finished_at=now + timedelta(seconds=3),
        usage=[usage],
        tool_calls=[tool],
    )


def test_a_finished_run_becomes_one_trace_with_its_calls(collector, monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    url, received = collector
    send_trace(finished_run(), url)
    _provider(url).force_flush()
    path, body = received[0]
    assert path == "/v1/traces"
    spans = ExportTraceServiceRequest.FromString(body).resource_spans[0].scope_spans[0].spans
    by_name = {span.name: span for span in spans}
    root = by_name["E6 run"]
    call, tool = by_name["planner: planner"], by_name["evidence: search_text"]
    assert call.parent_span_id == tool.parent_span_id == root.span_id
    assert call.end_time_unix_nano - call.start_time_unix_nano == 1_500_000_000
    counts = {a.key: a.value.int_value for a in call.attributes}
    assert counts["llm.token_count.total"] == 100
    assert tool.status.code == 2, "a failed tool call is an error"


def test_nothing_is_sent_without_an_address():
    before = _provider.cache_info().currsize
    send_trace(finished_run(), "")
    assert _provider.cache_info().currsize == before
