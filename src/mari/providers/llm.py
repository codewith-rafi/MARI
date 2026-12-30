"""One client for the LLM and the VLM: any OpenAI-compatible chat endpoint, with typed output and usage records."""

from __future__ import annotations

import base64
import json
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import openai
from pydantic import BaseModel, ValidationError

from ..config import ModelEndpoint
from ..contracts.base import utc_now
from ..contracts.trace import AgentRole, LLMUsage
from .pricing import PriceTable

_MIME = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}


@dataclass(frozen=True)
class ChatRequest:
    role: AgentRole
    prompt_name: str
    prompt_sha: str
    system: str
    user: str
    images: Sequence[Path] = field(default=())


class LLMError(RuntimeError):
    """The model could not be used. ``usage`` holds what the failed attempts cost."""

    def __init__(self, code: str, message: str, usage: list[LLMUsage] | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.usage = usage or []


class ChatModel(Protocol):
    name: str

    async def text(self, request: ChatRequest) -> tuple[str, LLMUsage]: ...

    async def structured[T: BaseModel](self, request: ChatRequest, output: type[T]) -> tuple[T, LLMUsage]: ...


def _image_part(path: Path) -> dict[str, Any]:
    data = base64.b64encode(path.read_bytes()).decode()
    return {"type": "image_url", "image_url": {"url": f"data:{_MIME[path.suffix.lower()]};base64,{data}"}}


def _strip_fence(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1].rsplit("```", 1)[0]
    return text.strip()


class OpenAICompatibleModel:
    def __init__(
        self,
        endpoint: ModelEndpoint,
        prices: PriceTable | None = None,
        client: openai.AsyncOpenAI | None = None,
    ) -> None:
        self.name = endpoint.model
        self._endpoint = endpoint
        self._prices = prices or PriceTable({})
        # A missing key should fail on the first call with a clear message, not while the application starts.
        self._client = client or openai.AsyncOpenAI(
            base_url=endpoint.base_url,
            api_key=endpoint.api_key.get_secret_value() or "missing",
            timeout=endpoint.timeout_s,
            max_retries=endpoint.max_retries,
        )

    async def text(self, request: ChatRequest) -> tuple[str, LLMUsage]:
        content, usage = await self._call(self._messages(request), request, None)
        if not content.strip():
            raise LLMError("empty_response", "the model returned no text", [usage])
        return content, usage

    async def structured[T: BaseModel](self, request: ChatRequest, output: type[T]) -> tuple[T, LLMUsage]:
        """Return validated output. If the first reply is invalid, the model gets the errors and one more try."""
        schema = output.model_json_schema()
        messages = self._messages(request)
        response_format: dict[str, Any] = {"type": "json_object"}
        if self._endpoint.structured_output == "json_schema":
            response_format = {"type": "json_schema", "json_schema": {"name": output.__name__, "schema": schema}}
        else:
            messages[0]["content"] += (
                "\n\nReply with one JSON object and nothing else. It must match this JSON Schema:\n"
                + json.dumps(schema, ensure_ascii=False)
            )
        spent: list[LLMUsage] = []
        for attempt in (1, 2):
            try:
                content, usage = await self._call(messages, request, response_format)
            except LLMError as error:
                raise LLMError(error.code, str(error), [*spent, *error.usage]) from error
            spent.append(usage)
            try:
                return output.model_validate_json(_strip_fence(content)), _combine(spent)
            except ValidationError as error:
                if attempt == 2:
                    raise LLMError("invalid_output", f"the reply does not match {output.__name__}", spent) from error
                problems = "; ".join(
                    f"{'.'.join(map(str, e['loc'])) or 'root'}: {e['msg']}" for e in error.errors()[:10]
                )
                messages += [
                    {"role": "assistant", "content": content or "(empty)"},
                    {"role": "user", "content": f"That JSON is not valid. {problems}. Send the corrected JSON object."},
                ]
        raise AssertionError("unreachable")

    @staticmethod
    def _messages(request: ChatRequest) -> list[dict[str, Any]]:
        content: Any = request.user
        if request.images:
            content = [{"type": "text", "text": request.user}, *(_image_part(path) for path in request.images)]
        return [{"role": "system", "content": request.system}, {"role": "user", "content": content}]

    async def _call(
        self, messages: list[dict[str, Any]], request: ChatRequest, response_format: dict[str, Any] | None
    ) -> tuple[str, LLMUsage]:
        if not self._endpoint.api_key.get_secret_value() and "deepseek.com" in self._endpoint.base_url:
            raise LLMError("no_api_key", "No API key is set. Add MARI_LLM__API_KEY and MARI_VLM__API_KEY to .env.")
        started_at, started = utc_now(), time.perf_counter()
        options: dict[str, Any] = {"response_format": response_format} if response_format else {}
        try:
            reply = await self._client.chat.completions.create(
                model=self._endpoint.model,
                messages=messages,  # type: ignore[arg-type]
                temperature=self._endpoint.temperature,
                max_tokens=self._endpoint.max_output_tokens,
                extra_body=self._endpoint.extra_body,
                **options,
            )
        except openai.APITimeoutError as error:
            raise LLMError("timeout", "the model did not answer in time") from error
        except openai.APIConnectionError as error:
            raise LLMError("unavailable", "the model endpoint cannot be reached") from error
        except openai.APIStatusError as error:
            raise LLMError(f"http_{error.status_code}", error.message) from error
        tokens = reply.usage
        cached = getattr(getattr(tokens, "prompt_tokens_details", None), "cached_tokens", None) or 0
        reasoning = getattr(getattr(tokens, "completion_tokens_details", None), "reasoning_tokens", None) or 0
        input_tokens = tokens.prompt_tokens if tokens else 0
        output_tokens = tokens.completion_tokens if tokens else 0
        usage = LLMUsage(
            call_id=uuid.uuid4().hex,
            role=request.role,
            requested_model=self._endpoint.model,
            served_model=reply.model,
            system_fingerprint=reply.system_fingerprint,
            prompt_name=request.prompt_name,
            prompt_sha=request.prompt_sha,
            input_tokens=input_tokens,
            cached_input_tokens=cached,
            output_tokens=output_tokens,
            reasoning_tokens=reasoning,
            images=len(request.images),
            latency_ms=(time.perf_counter() - started) * 1000,
            cost_usd=self._prices.cost(self._endpoint.model, input_tokens, cached, output_tokens, started_at),
            started_at=started_at,
        )
        choice = reply.choices[0]
        if choice.finish_reason == "length":
            raise LLMError("truncated", "the reply was cut off at max_output_tokens", [usage])
        return choice.message.content or "", usage


def _combine(attempts: list[LLMUsage]) -> LLMUsage:
    """One record for a call that needed a second attempt, so that repair costs are counted."""
    if len(attempts) == 1:
        return attempts[0]
    costs = [u.cost_usd for u in attempts]
    return attempts[-1].model_copy(
        update={
            "input_tokens": sum(u.input_tokens for u in attempts),
            "cached_input_tokens": sum(u.cached_input_tokens for u in attempts),
            "output_tokens": sum(u.output_tokens for u in attempts),
            "reasoning_tokens": sum(u.reasoning_tokens for u in attempts),
            "latency_ms": sum(u.latency_ms for u in attempts),
            "cost_usd": None if None in costs else sum(c for c in costs if c is not None),
            "attempts": len(attempts),
            "started_at": attempts[0].started_at,
        }
    )


class ScriptedModel:
    """Test double: ``reply`` maps a request to text, or to an object for ``structured``."""

    name = "scripted"

    def __init__(self, reply: Callable[[ChatRequest], Any]) -> None:
        self._reply = reply
        self.requests: list[ChatRequest] = []

    async def text(self, request: ChatRequest) -> tuple[str, LLMUsage]:
        self.requests.append(request)
        return str(self._reply(request)), self._usage(request)

    async def structured[T: BaseModel](self, request: ChatRequest, output: type[T]) -> tuple[T, LLMUsage]:
        self.requests.append(request)
        return output.model_validate(self._reply(request)), self._usage(request)

    def _usage(self, request: ChatRequest) -> LLMUsage:
        return LLMUsage(
            call_id=uuid.uuid4().hex,
            role=request.role,
            requested_model=self.name,
            served_model=self.name,
            prompt_name=request.prompt_name,
            prompt_sha=request.prompt_sha,
            input_tokens=len(request.system + request.user) // 4,
            output_tokens=1,
            images=len(request.images),
            latency_ms=0,
            started_at=utc_now(),
        )
