"""Optional traces for Phoenix, or another program that accepts OpenTelemetry over HTTP.

Every run already records its model calls, tool calls and errors. When the run ends, they are sent as spans with their
real start and end times. Nothing is sent unless ``MARI_TRACING_URL`` is set.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta
from functools import lru_cache
from typing import Any

from .contracts.api import RunDetail, RunStatus
from .contracts.trace import LLMUsage, ToolCallRecord

log = logging.getLogger(__name__)

_KIND = "openinference.span.kind"  # Phoenix groups spans by the names of this convention


def _nanoseconds(moment: datetime) -> int:
    return round(moment.timestamp() * 1e9)


@lru_cache
def _provider(url: str) -> Any:
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    # Phoenix sorts traces into projects by this name.
    provider = TracerProvider(resource=Resource({"service.name": "mari", "openinference.project.name": "mari"}))
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(f"{url.rstrip('/')}/v1/traces", timeout=5)))
    return provider


def _call(call: LLMUsage | ToolCallRecord) -> tuple[str, bool, dict[str, Any]]:
    """Name, success and attributes of one call."""
    if isinstance(call, ToolCallRecord):
        return (
            call.tool,
            call.ok,
            {
                _KIND: "TOOL",
                "tool.name": call.tool,
                "input.value": json.dumps(call.arguments, ensure_ascii=False, default=str),
                "input.mime_type": "application/json",
                "mari.error_code": call.error_code or "",
            },
        )
    details = {
        _KIND: "LLM",
        "llm.model_name": call.served_model,
        "llm.token_count.prompt": call.input_tokens,
        "llm.token_count.completion": call.output_tokens,
        "llm.token_count.total": call.input_tokens + call.output_tokens,
        "mari.prompt": f"{call.prompt_name} {call.prompt_sha[:12]}",
        "mari.images": call.images,
    }
    if call.cost_usd is not None:
        details["llm.cost.total"] = call.cost_usd
    return call.prompt_name, True, details


def send_trace(run: RunDetail, url: str) -> None:
    """Queue the spans of a finished run. A trace is a help for the developer, so a fault here never breaks a run."""
    if not url:
        return
    try:
        _send(run, url)
    except Exception as error:
        log.warning("the trace of %s was not sent: %s", run.run_id, error)


def _send(run: RunDetail, url: str) -> None:
    from opentelemetry import context
    from opentelemetry.trace import Status, StatusCode, set_span_in_context

    tracer = _provider(url).get_tracer("mari")
    calls = sorted([*run.usage, *run.tool_calls], key=lambda call: call.started_at)
    ends = [call.started_at + timedelta(milliseconds=call.latency_ms) for call in calls]
    root = tracer.start_span(
        f"{run.experiment_id} run",
        context=context.Context(),
        start_time=_nanoseconds(run.created_at),
        attributes={
            _KIND: "AGENT",
            "input.value": run.question,
            "output.value": "\n".join(claim.text for claim in run.report.claims) if run.report else "",
            "mari.run_id": run.run_id,
            "mari.answer_status": run.answer_status.value if run.answer_status else "",
        },
    )
    inside = set_span_in_context(root, context.Context())
    for call, end in zip(calls, ends, strict=True):
        name, ok, details = _call(call)
        span = tracer.start_span(
            f"{call.role.value}: {name}",
            context=inside,
            start_time=_nanoseconds(call.started_at),
            attributes={**details, "mari.role": call.role.value, "mari.attempts": call.attempts},
        )
        span.set_status(Status(StatusCode.OK if ok else StatusCode.ERROR))
        span.end(_nanoseconds(end))
    for error in run.errors:
        root.add_event(
            error.code,
            {"node": error.node, "message": error.message, "recovered": error.recovered},
            timestamp=_nanoseconds(error.at),
        )
    root.set_status(Status(StatusCode.ERROR if run.status is RunStatus.FAILED else StatusCode.OK))
    root.end(_nanoseconds(max([run.finished_at or run.created_at, *ends])))
