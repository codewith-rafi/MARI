from __future__ import annotations

import math
from collections.abc import Sequence

from mari.retrieval.bm25 import term_id, tokenise


class BagOfWordsEmbedder:
    """Deterministic stand-in for BGE-M3: texts that share words get similar vectors."""

    name = "bag-of-words"
    dimension = 64

    def __init__(self) -> None:
        self.embedded: list[str] = []
        self.fail_after: int | None = None

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self.dimension
        for token in tokenise(text):
            vector[term_id(token) % self.dimension] += 1
        length = math.sqrt(sum(v * v for v in vector)) or 1
        return [v / length for v in vector] if any(vector) else [1.0] + [0.0] * (self.dimension - 1)

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if self.fail_after is not None and len(self.embedded) >= self.fail_after:
            raise RuntimeError("the computer went to sleep")
        self.embedded += texts
        return [self._vector(text) for text in texts]

    async def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


class KeywordReranker:
    """Prefers passages that contain one word."""

    name = "keyword"

    def __init__(self, keyword: str) -> None:
        self.keyword = keyword
        self.seen: list[str] = []

    async def score(self, query: str, passages: Sequence[str]) -> list[float]:
        self.seen = list(passages)
        return [0.9 if self.keyword in passage else 0.1 for passage in passages]
