"""BM25 as sparse vectors. Qdrant adds the IDF part itself (``Modifier.IDF``); this module computes the rest.

score(q, d) = sum over query terms of  IDF(t) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * |d| / avgdl))
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

import snowballstemmer

#: Part of the index version: change it whenever ``tokenise`` changes.
TOKENISER_VERSION = "1"

_STOPWORD_LIST = """
a an and are as at be been but by can did do does for from had has have how if in into is it its may more most
no not of on or our such than that the their them then there these they this those to was we were what when
where which while who whom whose why will with would
"""
_STOPWORDS = frozenset(_STOPWORD_LIST.split())
_WORD = re.compile(r"\d+(?:[.,]\d+)+|\w+(?:[-‐‑–/+]\w+)*", re.UNICODE)
_PART = re.compile(r"\w+", re.UNICODE)
_stemmer = snowballstemmer.stemmer("english")


@lru_cache(maxsize=200_000)
def _stem(word: str) -> str:
    return _stemmer.stemWord(word) if word.isalpha() else word


def tokenise(text: str) -> list[str]:
    """Words, stemmed. A compound such as 'MIMIC-CXR' gives 'mimic', 'cxr' and 'mimiccxr', so every spelling matches."""
    tokens: list[str] = []
    for match in _WORD.finditer(unicodedata.normalize("NFKC", text).casefold()):
        word = match[0]
        if word[0].isdigit() and re.fullmatch(r"[\d.,]+", word):
            tokens.append(word.replace(",", ""))
            continue
        parts = _PART.findall(word)
        tokens += [_stem(part) for part in parts if part not in _STOPWORDS]
        if len(parts) > 1:
            tokens.append("".join(parts))
    return tokens


def term_id(token: str) -> int:
    return int.from_bytes(hashlib.blake2b(token.encode(), digest_size=4).digest(), "big")


@dataclass(frozen=True)
class SparseTerms:
    indices: list[int]
    values: list[float]


@dataclass(frozen=True)
class BM25Encoder:
    average_length: float
    k1: float = 1.2
    b: float = 0.75

    @classmethod
    def fit(cls, texts: Sequence[str]) -> BM25Encoder:
        lengths = [len(tokenise(text)) for text in texts]
        return cls(average_length=max(1.0, sum(lengths) / max(1, len(lengths))))

    def document(self, text: str) -> SparseTerms:
        tokens = tokenise(text)
        norm = self.k1 * (1 - self.b + self.b * len(tokens) / self.average_length)
        counts = Counter(term_id(token) for token in tokens)
        return SparseTerms(list(counts), [tf * (self.k1 + 1) / (tf + norm) for tf in counts.values()])

    @staticmethod
    def query(text: str) -> SparseTerms:
        """Empty when the query has only stop words."""
        counts = Counter(term_id(token) for token in tokenise(text))
        return SparseTerms(list(counts), [float(n) for n in counts.values()])
