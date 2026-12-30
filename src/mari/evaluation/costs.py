"""What a run will cost, before it starts, and what it has cost so far."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from statistics import fmean

from ..contracts.experiment import ExperimentConfig, Orchestration, RetrievalFactor, draft_pairs
from ..contracts.trace import LLMUsage
from ..providers.pricing import PriceTable
from .records import StoredAnswer

# Two moments used only to look up the two price levels: a Sunday, and a Monday inside DeepSeek's peak window.
OFF_PEAK = datetime(2026, 1, 4, 12, tzinfo=UTC)
PEAK = datetime(2026, 1, 5, 2, tzinfo=UTC)


@dataclass(frozen=True)
class Tokens:
    """Average use for one question."""

    input: float
    output: float


@dataclass(frozen=True)
class CostLine:
    name: str  # one condition, or two that share a draft, such as "E5+E6"
    questions: int
    tokens: Tokens
    measured_on: int  # number of real answers behind the estimate; 0 means it rests on assumptions
    off_peak: float | None
    peak: float | None
    ceiling: float | None


def assumed_tokens(config: ExperimentConfig) -> Tokens:
    """A rough guess for a condition that has never run. Replaced by measurements as soon as there are any."""
    f = config.factors
    used, written = 1_500.0, 600.0
    if f.retrieval is not RetrievalFactor.NONE:
        used, written = used + 3 * 6_000 + config.budget.max_evidence_tokens, written + 3 * 400 + 1_000
    if f.graph:
        used, written = used + 3 * 1_500, written + 3 * 200
    if f.multimodal:
        used, written = used + 4 * 2_500, written + 4 * 500
    if f.verification:
        used, written = used + 2 * config.budget.max_evidence_tokens + 4_000, written + 2_500
    if f.orchestration is Orchestration.SINGLE_AGENT:
        used *= 1.5  # one growing conversation is sent again at each step
    return Tokens(used, written)


def _price(prices: PriceTable, model: str, tokens: Tokens, when: datetime) -> float | None:
    return prices.cost(model, round(tokens.input), 0, round(tokens.output), when)


def estimate(
    configs: Sequence[ExperimentConfig],
    remaining: dict[str, int],
    earlier: Iterable[StoredAnswer],
    prices: PriceTable,
    model: str,
    max_output_tokens: int,
) -> list[CostLine]:
    """No discount for cached input is assumed, so the estimate errs on the high side.

    Two conditions that share a draft are one line. The checked one contains everything the other one costs.
    """
    seen: dict[str, list[StoredAnswer]] = {}
    for answer in earlier:
        if not answer.stand_in:
            seen.setdefault(answer.result.manifest.config_hash, []).append(answer)
    lines = []
    shared = draft_pairs(configs)
    for config in configs:
        name = config.experiment_id
        if name in shared.values():
            continue
        n = remaining.get(name, 0)
        if base := shared.get(name):
            n, name = max(n, remaining.get(base, 0)), f"{base}+{name}"
        measured = seen.get(config.config_hash, [])
        if measured:
            tokens = Tokens(
                fmean(sum(u.input_tokens for u in a.result.usage) for a in measured),
                fmean(sum(u.output_tokens for u in a.result.usage) for a in measured),
            )
        else:
            tokens = assumed_tokens(config)
        most_output = min(config.budget.max_llm_calls * max_output_tokens, config.budget.max_total_tokens)
        most = Tokens(config.budget.max_total_tokens - most_output, most_output)
        costs = [_price(prices, model, t, w) for t, w in ((tokens, OFF_PEAK), (tokens, PEAK), (most, PEAK))]
        off_peak, peak, ceiling = (None if c is None else c * n for c in costs)
        lines.append(CostLine(name, n, tokens, len(measured), off_peak, peak, ceiling))
    return lines


def total(values: Iterable[float | None]) -> float | None:
    """None as soon as one part is unknown, because an unknown cost is not zero."""
    items = list(values)
    return None if any(v is None for v in items) else sum(v for v in items if v is not None)


def distinct(usage: Iterable[LLMUsage]) -> list[LLMUsage]:
    """Each call once. Two conditions that share a draft both list the calls that made it."""
    return list({u.call_id: u for u in usage}.values())


def spent(usage: Iterable[LLMUsage]) -> float | None:
    return total(u.cost_usd for u in distinct(usage))


def standard_cost(usage: Iterable[LLMUsage], prices: PriceTable) -> float | None:
    """Cost at off-peak prices without cache discounts.

    The bill also depends on the time of day and on what ran just before, so it cannot be compared between conditions.
    This can.
    """
    return total(prices.cost(u.requested_model, u.input_tokens, 0, u.output_tokens, OFF_PEAK) for u in usage)
