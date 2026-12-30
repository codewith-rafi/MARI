"""Cost of a model call, from ``configs/pricing.yaml``."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import yaml
from pydantic import BaseModel


class Rates(BaseModel):
    """USD per million tokens."""

    input: float
    cached_input: float
    output: float


class ModelPrice(BaseModel):
    off_peak: Rates
    peak: Rates | None = None
    peak_hours_utc: list[tuple[int, int]] = []

    def at(self, when: datetime) -> Rates:
        busy = when.weekday() < 5 and any(start <= when.hour < end for start, end in self.peak_hours_utc)
        return self.peak if busy and self.peak else self.off_peak


class PriceTable:
    def __init__(self, prices: dict[str, ModelPrice]) -> None:
        self._prices = prices

    @classmethod
    def load(cls, path: Path) -> PriceTable:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        return cls({name: ModelPrice.model_validate(price) for name, price in data.items()})

    def cost(self, model: str, input_tokens: int, cached: int, output_tokens: int, when: datetime) -> float | None:
        """``cached`` is part of ``input_tokens``. Unknown models give None: a cost that is not known, not zero."""
        price = self._prices.get(model)
        if price is None:
            return None
        rates = price.at(when)
        total = (input_tokens - cached) * rates.input + cached * rates.cached_input + output_tokens * rates.output
        return total / 1_000_000
