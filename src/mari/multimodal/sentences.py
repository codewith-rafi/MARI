"""Sentences of a paper and the figures and tables they refer to."""

from __future__ import annotations

import re

from ..contracts.labels import normalise_label

_SENTENCE_END = re.compile(
    r"(?<!\bFig\.)(?<!\bFigs\.)(?<!\bTab\.)(?<!\bal\.)(?<!\bvs\.)(?<!\bi\.e\.)(?<!\be\.g\.)(?<!\bcf\.)(?<!\bEq\.)"
    r"(?<=[.!?])\s+(?=[A-Z(\[])"
)
REFERENCE = re.compile(
    r"\b(?:supplementary\s+|extended\s+data\s+)?(?:fig(?:ure)?s?|tab(?:le)?s?)\b\.?\s*[A-Z]?\d{1,3}", re.IGNORECASE
)


def split_sentences(text: str) -> list[str]:
    return [part for part in _SENTENCE_END.split(" ".join(text.split())) if part]


def references(sentence: str) -> set[str]:
    """Normalised labels, such as {'Figure 2'}. 'Figs. 2 and 3' gives the first only."""
    return {normalise_label(match[0]) for match in REFERENCE.finditer(sentence)}


def word_set(words: str) -> frozenset[str]:
    return frozenset(words.split())
