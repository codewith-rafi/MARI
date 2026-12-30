"""Usage, tool calls and errors. Recorded for every run, because cost and recovery are results too."""

from __future__ import annotations

from enum import StrEnum

from pydantic import Field

from .base import Contract, Sha256, UtcDatetime


class AgentRole(StrEnum):
    PLANNER = "planner"
    EVIDENCE = "evidence"
    MULTIMODAL = "multimodal"
    SYNTHESIS = "synthesis"
    VERIFICATION = "verification"
    SINGLE = "single_agent"
    SYSTEM = "system"  # deterministic nodes


class LLMUsage(Contract):
    """One model call."""

    call_id: str
    role: AgentRole
    requested_model: str
    served_model: str = Field(description="As returned by the provider: hosted names can move to new weights.")
    system_fingerprint: str | None = None
    prompt_name: str
    prompt_sha: str
    input_tokens: int = Field(ge=0)
    cached_input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(ge=0)
    reasoning_tokens: int = Field(default=0, ge=0)
    images: int = Field(default=0, ge=0)
    latency_ms: float = Field(ge=0)
    cost_usd: float | None = Field(default=None, ge=0)
    attempts: int = Field(default=1, ge=1)
    started_at: UtcDatetime


class ToolCallRecord(Contract):
    """One MCP tool call, successful or not."""

    call_id: str
    role: AgentRole
    tool: str
    arguments: dict[str, object]
    ok: bool
    error_code: str | None = None
    attempts: int = Field(default=1, ge=1)
    latency_ms: float = Field(ge=0)
    started_at: UtcDatetime


class RunError(Contract):
    node: str
    code: str
    message: str
    recovered: bool
    at: UtcDatetime


class RunManifest(Contract):
    """Everything needed to say exactly what produced a result."""

    experiment_id: str
    config_hash: str
    corpus_version: str
    corpus_sha256: Sha256
    index_version: str
    graph_version: str | None = None
    llm: str
    vlm: str
    text_embedding: str
    reranker: str | None = None
    visual_embedding: str | None = None
    prompt_hashes: dict[str, str] = {}
    code_version: str = Field(description="Hash of the program's source files.")
    visual_index_version: str | None = None
    chunking: str | None = Field(default=None, description="Which rule cut the text into passages.")
    model_settings: dict[str, str] = Field(
        default={}, description="Temperature, thinking mode, output limit and similar, for the LLM and the VLM."
    )
    seed: int | None = None
