"""BGE-M3 and the BGE reranker, run locally. The weights load on first use and stay in memory."""

from __future__ import annotations

import asyncio
import gc
import threading
from collections.abc import Callable, Sequence
from typing import Any, Literal

from ..model_files import locate

Device = Literal["auto", "cuda", "cpu"]


def _placement(device: Device) -> tuple[str, dict[str, Any]]:
    """Half precision on a GPU halves the memory: both text models then need about 2.5 GB together."""
    import torch

    chosen = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    return chosen, {"dtype": torch.float16 if chosen == "cuda" else torch.float32}


def _with_smaller_batches[T](run: Callable[[int], T], batch_size: int) -> T:
    """The GPU is shared with other models, so halve the batch when memory runs out instead of failing."""
    import torch

    while True:
        try:
            return run(batch_size)
        except torch.OutOfMemoryError:
            if batch_size == 1:
                raise
        batch_size //= 2
        gc.collect()
        torch.cuda.empty_cache()


class BgeM3Embedder:
    """Dense vectors only. BM25 is separate, so the sparse half of BGE-M3 is not used."""

    dimension = 1024

    def __init__(
        self, name: str = "BAAI/bge-m3", device: Device = "auto", batch_size: int = 32, max_tokens: int = 1024
    ) -> None:
        self.name = name
        self._device: Device = device
        self._batch_size = batch_size
        self._max_tokens = max_tokens
        self._model: Any = None
        self._lock = threading.Lock()

    def _vectors(self, texts: Sequence[str]) -> Any:
        with self._lock:
            if self._model is None:
                from sentence_transformers import SentenceTransformer

                device, model_kwargs = _placement(self._device)
                model = SentenceTransformer(locate(self.name), device=device, model_kwargs=model_kwargs)
                model.max_seq_length = self._max_tokens
                self._model = model
            vectors = _with_smaller_batches(
                lambda size: self._model.encode(
                    list(texts), batch_size=size, normalize_embeddings=True, show_progress_bar=False
                ),
                self._batch_size,
            )
        return vectors.astype("float32")

    def _encode(self, texts: Sequence[str]) -> list[list[float]]:
        return self._vectors(texts).tolist()

    def neighbour_similarity(self, texts: Sequence[str]) -> list[float]:
        """Cosine of each text and the next one, for cutting a paper where the subject changes.

        Pass this method to ``chunk_document``. Rounded, because the last digits depend on the batch size.
        """
        if len(texts) < 2:
            return []
        vectors = self._vectors(texts)
        return [round(float(value), 4) for value in (vectors[:-1] * vectors[1:]).sum(axis=1)]

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return await asyncio.to_thread(self._encode, texts) if texts else []

    async def embed_query(self, text: str) -> list[float]:
        # BGE-M3 needs no instruction in front of a query, unlike the older BGE models.
        return (await asyncio.to_thread(self._encode, [text]))[0]


class BgeReranker:
    """Reads the query and the passage together. Scores are between 0 and 1."""

    def __init__(
        self,
        name: str = "BAAI/bge-reranker-v2-m3",
        device: Device = "auto",
        batch_size: int = 16,
        max_tokens: int = 1024,
    ) -> None:
        self.name = name
        self._device: Device = device
        self._batch_size = batch_size
        self._max_tokens = max_tokens
        self._model: Any = None
        self._lock = threading.Lock()

    def _predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        with self._lock:
            if self._model is None:
                import torch
                from sentence_transformers import CrossEncoder

                device, model_kwargs = _placement(self._device)
                self._model = CrossEncoder(
                    locate(self.name),
                    device=device,
                    max_length=self._max_tokens,
                    model_kwargs=model_kwargs,
                    activation_fn=torch.nn.Sigmoid(),
                )
            scores = _with_smaller_batches(
                lambda size: self._model.predict(pairs, batch_size=size, show_progress_bar=False), self._batch_size
            )
        return [float(score) for score in scores]

    async def score(self, query: str, passages: Sequence[str]) -> list[float]:
        return await asyncio.to_thread(self._predict, [(query, passage) for passage in passages]) if passages else []
