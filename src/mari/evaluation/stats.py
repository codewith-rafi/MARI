"""Uncertainty of a score, and of the difference between two conditions answering the same questions."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

RESAMPLES = 10_000


@dataclass(frozen=True)
class Interval:
    n: int
    value: float
    low: float
    high: float


@dataclass(frozen=True)
class Difference(Interval):
    p_value: float


def _resampled_means(values: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return values[rng.integers(0, len(values), (RESAMPLES, len(values)))].mean(axis=1)


def mean_interval(values: Sequence[float], seed: int = 0) -> Interval | None:
    """Mean with a 95% percentile bootstrap interval over questions."""
    if not values:
        return None
    data = np.asarray(values, dtype=float)
    low, high = np.percentile(_resampled_means(data, seed), [2.5, 97.5])
    return Interval(len(data), float(data.mean()), float(low), float(high))


def paired_difference(new: Mapping[str, float], old: Mapping[str, float], seed: int = 0) -> Difference | None:
    """Mean of ``new - old`` over the questions both have, resampling whole questions.

    The p-value comes from a separate test: if the condition made no difference, the sign of each question's difference
    would be a coin flip.
    """
    shared = sorted(new.keys() & old.keys())
    if not shared:
        return None
    data = np.asarray([new[q] - old[q] for q in shared], dtype=float)
    low, high = np.percentile(_resampled_means(data, seed), [2.5, 97.5])
    rng = np.random.default_rng(seed + 1)
    flipped = (rng.integers(0, 2, (RESAMPLES, len(data))) * 2 - 1) @ data / len(data)
    # The small tolerance keeps rounding noise from turning a tie into a smaller value.
    extreme = int((np.abs(flipped) >= abs(data.mean()) - 1e-12).sum())
    return Difference(len(data), float(data.mean()), float(low), float(high), (extreme + 1) / (RESAMPLES + 1))


def holm(p_values: Mapping[str, float]) -> dict[str, float]:
    """Holm's correction, for looking at several comparisons at once."""
    adjusted, highest = {}, 0.0
    for i, (name, p) in enumerate(sorted(p_values.items(), key=lambda item: item[1])):
        highest = max(highest, min(1.0, p * (len(p_values) - i)))
        adjusted[name] = highest
    return adjusted


def agreement(pairs: Sequence[tuple[float, float]]) -> tuple[float, float | None]:
    """Share of equal ratings, and Cohen's kappa with quadratic weights (None when one side never varies)."""
    if not pairs:
        raise ValueError("no pairs to compare")
    a, b = np.asarray(pairs, dtype=float).T
    same = float((a == b).mean())
    observed = ((a - b) ** 2).mean()
    expected = ((a[:, None] - b[None, :]) ** 2).mean()
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return same, None
    return same, float(1 - observed / expected)
