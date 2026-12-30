"""The agents' side of MCP: discover the tools, check them against the contract, call them, retry and record."""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass
from typing import Any, Self

from mcp import Client, MCPError
from mcp.server.mcpserver import MCPServer
from mcp_types import TextContent, Tool
from pydantic import ValidationError

from ..contracts.base import Contract, utc_now
from ..contracts.mcp_tools import TOOLS, ToolErrorCode, parse_tool_error
from ..contracts.trace import AgentRole, ToolCallRecord

_BACKOFF_S = 0.5


class ToolsUnavailable(RuntimeError):
    """The server cannot be reached, or it does not offer the tools this version needs."""


class ToolFailure(RuntimeError):
    """A call that still failed after its retries."""

    def __init__(self, code: ToolErrorCode, message: str, record: ToolCallRecord) -> None:
        super().__init__(message)
        self.code = code
        self.record = record


@dataclass(frozen=True)
class ToolResult[T: Contract]:
    output: T
    record: ToolCallRecord


class ToolClient:
    """One connection, used by all the agents of one run. Parallel calls are fine."""

    def __init__(
        self,
        server: str | MCPServer,
        *,
        timeout_s: float = 45,
        retries: int = 2,
        backoff_s: float = _BACKOFF_S,
    ) -> None:
        self._client = Client(server, keep_open_on_network_error=isinstance(server, str))
        self._timeout_s = timeout_s
        self._retries = retries
        self._backoff_s = backoff_s
        self.tools: dict[str, Tool] = {}

    async def __aenter__(self) -> Self:
        entered = False
        try:
            async with asyncio.timeout(self._timeout_s):
                await self._client.__aenter__()
                entered = True
                await self._discover()
        except ToolsUnavailable:
            await self._client.__aexit__(None, None, None)
            raise
        except Exception as error:
            if entered:
                await self._client.__aexit__(None, None, None)
            raise ToolsUnavailable("The MCP server cannot be reached. Is it running?") from error
        return self

    async def __aexit__(self, *_: object) -> None:
        await self._client.__aexit__(None, None, None)

    async def _discover(self) -> None:
        cursor = None
        while True:
            page = await self._client.list_tools(cursor=cursor)
            self.tools |= {tool.name: tool for tool in page.tools}
            cursor = page.next_cursor
            if cursor is None:
                break
        for name, contract in TOOLS.items():
            tool = self.tools.get(name)
            if tool is None:
                raise ToolsUnavailable(f"the MCP server does not offer '{name}'")
            offered = set(tool.input_schema.get("properties", {}))
            expected = set(contract.input.model_fields)
            if offered != expected:
                raise ToolsUnavailable(
                    f"'{name}' has other arguments than expected: {sorted(offered ^ expected)}. "
                    "The server and the application are different versions."
                )

    @property
    def raw(self) -> Client:
        """For resources and prompts."""
        return self._client

    async def call(self, role: AgentRole, name: str, request: Contract) -> ToolResult[Any]:
        return await self.call_raw(role, name, request.model_dump(mode="json", exclude_none=True))

    async def call_raw(self, role: AgentRole, name: str, arguments: dict[str, Any]) -> ToolResult[Any]:
        """Call with unchecked arguments, for an agent that wrote them itself. The server validates them."""
        started_at, started = utc_now(), time.perf_counter()
        attempt = 0
        while True:
            attempt += 1
            code, message, output = await self._attempt(name, arguments)
            if code is None or not code.retryable or attempt > self._retries:
                break
            await asyncio.sleep(self._backoff_s * 2 ** (attempt - 1))
        record = ToolCallRecord(
            call_id=uuid.uuid4().hex,
            role=role,
            tool=name,
            arguments=arguments,
            ok=code is None,
            error_code=code.value if code else None,
            attempts=attempt,
            latency_ms=(time.perf_counter() - started) * 1000,
            started_at=started_at,
        )
        if code is not None:
            raise ToolFailure(code, message, record)
        assert output is not None
        return ToolResult(output, record)

    async def _attempt(self, name: str, arguments: dict[str, Any]) -> tuple[ToolErrorCode | None, str, Contract | None]:
        contract = TOOLS.get(name)
        if contract is None:
            return ToolErrorCode.INVALID_ARGUMENT, f"there is no tool '{name}'", None
        try:
            async with asyncio.timeout(self._timeout_s):
                result = await self._client.call_tool(name, arguments)
        except TimeoutError:
            return ToolErrorCode.TIMEOUT, f"{name} did not answer in {self._timeout_s:g} s", None
        except (MCPError, OSError) as error:
            return ToolErrorCode.UNAVAILABLE, f"the MCP server did not answer: {error}", None
        except RuntimeError as error:  # the result does not match the advertised schema
            return ToolErrorCode.INTERNAL, str(error), None
        if result.is_error:
            text = " ".join(part.text for part in result.content if isinstance(part, TextContent))
            return parse_tool_error(text), text, None
        try:
            return None, "", contract.output.model_validate(result.structured_content)
        except ValidationError as error:
            return ToolErrorCode.INTERNAL, f"{name} returned data in an unknown shape: {error}", None
