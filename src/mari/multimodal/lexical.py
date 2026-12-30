"""BM25 weights for captions and table text, as sparse vectors for Qdrant. Qdrant supplies the IDF part."""

from __future__ import annotations

import re
import unicodedata
import zlib
from collections import Counter
from collections.abc import Iterable

K1, B = 1.2, 0.75
_WORD = re.compile(r"[a-z0-9]+(?:[-.][a-z0-9]+)*")
_STOPWORDS = frozenset(
    {"a", "an", "and", "are", "as", "at", "be", "by", "does", "for", "from", "how", "in", "is", "it", "its", "of"}
    | {"on", "or", "that", "the", "this", "to", "was", "were", "what", "which", "with"}
)


def words(text: str) -> list[str]:
    """'MIMIC-CXR' gives mimic-cxr, mimic and cxr, so either spelling of a name finds the other."""
    found: list[str] = []
    for word in _WORD.findall(unicodedata.normalize("NFKC", text).lower()):
        if word in _STOPWORDS:
            continue
        found.append(word)
        if "-" in word:
            found += [part for part in word.split("-") if part and part not in _STOPWORDS]
    return found


def _index(word: str) -> int:
    return zlib.crc32(word.encode())


def _merge(pairs: Iterable[tuple[int, float]]) -> tuple[list[int], list[float]]:
    """Sparse vectors need unique indices; the rare hash collision is added up."""
    total: dict[int, float] = {}
    for index, value in pairs:
        total[index] = total.get(index, 0.0) + value
    return list(total), list(total.values())


def document_vector(tokens: list[str], average_length: float) -> tuple[list[int], list[float]]:
    norm = K1 * (1 - B + B * len(tokens) / max(average_length, 1.0))
    return _merge((_index(w), n * (K1 + 1) / (n + norm)) for w, n in Counter(tokens).items())


def query_vector(text: str) -> tuple[list[int], list[float]]:
    return _merge((_index(w), 1.0) for w in dict.fromkeys(words(text)))
