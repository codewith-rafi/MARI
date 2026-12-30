"""Experiment configuration. One file per condition; neighbouring conditions differ in exactly one factor.

One extra comparison is exempt: the whole system against its text-only starting point.
"""

from __future__ import annotations

from collections.abc import Iterable
from enum import StrEnum
from pathlib import Path
from typing import Self

import yaml
from pydantic import ConfigDict, Field, model_validator

from .base import Contract, canonical_json, short_hash


class RetrievalFactor(StrEnum):
    NONE = "none"
    DENSE = "dense"
    HYBRID = "hybrid"


class Orchestration(StrEnum):
    MULTI_AGENT = "multi_agent"
    SINGLE_AGENT = "single_agent"


class Factors(Contract):
    """What the experiment varies."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    retrieval: RetrievalFactor
    rerank: bool = False
    graph: bool = False
    multimodal: bool = False
    verification: bool = False
    orchestration: Orchestration = Orchestration.MULTI_AGENT

    @model_validator(mode="after")
    def _possible(self) -> Self:
        if self.retrieval is RetrievalFactor.NONE and (
            self.rerank or self.graph or self.multimodal or self.verification
        ):
            raise ValueError("a run without retrieval cannot rerank, use the graph, read figures or verify")
        return self

    def differences(self, other: Factors) -> list[str]:
        mine, theirs = self.model_dump(), other.model_dump()
        return [name for name in mine if mine[name] != theirs[name]]


class Budget(Contract):
    """Held equal across conditions so that no condition wins by reading or spending more."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_evidence_tokens: int = Field(default=8000, ge=500, description="Evidence shown to the writer of the answer.")
    max_llm_calls: int = Field(default=30, ge=1)
    max_tool_calls: int = Field(
        default=80, ge=0, description="High enough that graph lookups never take the place of a search."
    )
    max_total_tokens: int = Field(default=200_000, ge=1000)
    max_subquestions: int = Field(default=5, ge=1, le=10)
    max_evidence_rounds: int = Field(default=2, ge=1, le=5)
    max_revisions: int = Field(default=1, ge=0, le=3)
    max_parallel: int = Field(default=3, ge=1, le=8)
    node_timeout_s: float = Field(default=180, gt=0)
    tool_timeout_s: float = Field(default=45, gt=0)
    run_timeout_s: float = Field(default=900, gt=0)
    tool_retries: int = Field(default=2, ge=0, le=5)


class RetrievalSettings(Contract):
    model_config = ConfigDict(frozen=True, extra="forbid")

    top_k: int = Field(default=10, ge=1, le=50)
    candidates: int = Field(default=50, ge=1, le=200)
    rrf_k: int = Field(default=60, ge=1)
    visual_top_k: int = Field(default=5, ge=1, le=20)
    graph_max_hops: int = Field(default=3, ge=1, le=4)
    graph_limit: int = Field(default=20, ge=1, le=100)


class ExperimentConfig(Contract):
    model_config = ConfigDict(frozen=True, extra="forbid")

    experiment_id: str = Field(pattern=r"^[A-Z][A-Z0-9_-]{0,15}$")
    name: str
    tests: str = Field(description="The question this condition answers.")
    compare_with: str | None = Field(default=None, description="The condition it is paired with in the analysis.")
    whole_system_against: str | None = Field(
        default=None,
        description="A second comparison, of everything added together. It may change several factors, so it says "
        "whether the whole helps, not which part does. Only one condition may have it.",
    )
    factors: Factors
    budget: Budget = Budget()
    retrieval: RetrievalSettings = RetrievalSettings()
    prompt_set: str = "v1"

    @property
    def comparisons(self) -> list[str]:
        """The conditions this one is compared with in the main table."""
        return [other for other in (self.compare_with, self.whole_system_against) if other is not None]

    @property
    def config_hash(self) -> str:
        return short_hash(canonical_json(self.model_dump(mode="json")))

    @classmethod
    def load(cls, path: Path) -> ExperimentConfig:
        return cls.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def load_experiments(directory: Path) -> dict[str, ExperimentConfig]:
    """Load every condition and check that the design is controlled."""
    configs = [ExperimentConfig.load(path) for path in sorted(directory.glob("*.yaml"))]
    by_id = {config.experiment_id: config for config in configs}
    if len(by_id) != len(configs):
        raise ValueError("two files define the same experiment_id")
    if sum(config.whole_system_against is not None for config in configs) > 1:
        raise ValueError("only one condition may be compared as a whole system")
    for config, name in ((c, n) for c in configs for n in c.comparisons):
        other = by_id.get(name)
        if other is None:
            raise ValueError(f"{config.experiment_id} is compared with unknown {name}")
        changed = config.factors.differences(other.factors)
        if name == config.compare_with and len(changed) != 1:
            raise ValueError(f"{config.experiment_id} vs {other.experiment_id} must change one factor, not {changed}")
        if (config.budget, config.retrieval, config.prompt_set) != (other.budget, other.retrieval, other.prompt_set):
            raise ValueError(f"{config.experiment_id} vs {other.experiment_id} must share budget, settings and prompts")
    return by_id


def draft_pairs(configs: Iterable[ExperimentConfig]) -> dict[str, str]:
    """Verified condition -> the same condition without verification.

    The two continue from one draft. Their difference is then the checking alone, not two different drafts.
    """
    present = {config.experiment_id: config for config in configs}
    return {
        config.experiment_id: base.experiment_id
        for config in present.values()
        if config.factors.verification
        and (base := present.get(config.compare_with or ""))
        and config.factors.differences(base.factors) == ["verification"]
    }
