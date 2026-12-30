"""The loading and batching code with tiny random XLM-RoBERTa models, the architecture both BGE models use.

This shows that the code runs. It says nothing about search quality, which needs the real weights.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import (
    PreTrainedTokenizerFast,
    XLMRobertaConfig,
    XLMRobertaForSequenceClassification,
    XLMRobertaModel,
)

from mari.interfaces import Reranker, TextEmbedder
from mari.retrieval.check import check
from mari.retrieval.models import BgeM3Embedder, BgeReranker, _with_smaller_batches


@pytest.fixture(scope="module")
def tiny(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    torch.manual_seed(0)
    words = ["<s>", "<pad>", "</s>", "<unk>", "lung", "nodule", "report", "model"]
    raw = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    raw.post_processor = processors.RobertaProcessing(("</s>", 2), ("<s>", 0))
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=raw, bos_token="<s>", eos_token="</s>", cls_token="<s>", sep_token="</s>", pad_token="<pad>",
        unk_token="<unk>",
    )  # fmt: skip
    config = XLMRobertaConfig(
        vocab_size=len(words), hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=16,
        max_position_embeddings=1100, type_vocab_size=1, num_labels=1,
    )  # fmt: skip
    root = tmp_path_factory.mktemp("models")
    for name, kind in (("embedder", XLMRobertaModel), ("reranker", XLMRobertaForSequenceClassification)):
        kind(config).save_pretrained(root / name)
        tokenizer.save_pretrained(root / name)
    return {"embedder": root / "embedder", "reranker": root / "reranker"}


async def test_embedder_gives_unit_vectors_in_order(tiny: dict[str, Path]) -> None:
    embedder = BgeM3Embedder(str(tiny["embedder"]), device="cpu", batch_size=2)
    assert isinstance(embedder, TextEmbedder)
    texts = ["lung nodule", "report", "lung " * 3000]
    vectors = await embedder.embed_documents(texts)
    assert [math.hypot(*v) for v in vectors] == pytest.approx([1, 1, 1], abs=1e-5)
    assert await embedder.embed_query("report") == pytest.approx(vectors[1], abs=1e-5)
    assert await embedder.embed_documents([]) == []


async def test_neighbour_similarity_is_the_cosine_of_neighbours(tiny: dict[str, Path]) -> None:
    embedder = BgeM3Embedder(str(tiny["embedder"]), device="cpu", batch_size=2)
    texts = ["lung nodule", "lung nodule", "report model report", "lung"]
    a, b, c, d = await embedder.embed_documents(texts)
    values = embedder.neighbour_similarity(texts)
    expected = [sum(x * y for x, y in zip(p, q, strict=True)) for p, q in ((a, b), (b, c), (c, d))]
    assert values == pytest.approx(expected, abs=1e-3)
    assert values[0] == pytest.approx(1, abs=1e-3)
    assert embedder.neighbour_similarity(["lung"]) == []


async def test_reranker_scores_are_probabilities_in_order(tiny: dict[str, Path]) -> None:
    reranker = BgeReranker(str(tiny["reranker"]), device="cpu", batch_size=2)
    assert isinstance(reranker, Reranker)
    passages = ["lung", "nodule report", "model " * 3000]
    scores = await reranker.score("lung", passages)
    assert all(0 < score < 1 for score in scores)
    assert await reranker.score("lung", passages[1:2]) == pytest.approx(scores[1:2], abs=1e-5)
    assert await reranker.score("lung", []) == []


def test_batch_is_halved_when_the_gpu_is_full() -> None:
    tried = []

    def run(size: int) -> str:
        tried.append(size)
        if size > 2:
            raise torch.OutOfMemoryError
        return "done"

    assert _with_smaller_batches(run, 8) == "done"
    assert tried == [8, 4, 2]


async def test_check_notices_a_model_that_does_not_understand(tiny: dict[str, Path], capsys) -> None:
    embedder = BgeM3Embedder(str(tiny["embedder"]), device="cpu")
    reranker = BgeReranker(str(tiny["reranker"]), device="cpu")
    assert not await check(embedder, reranker)
    assert "instead of 1024" in capsys.readouterr().out
    embedder.dimension = 16
    assert not await check(embedder, reranker, rerank_passages=2)
    assert "FAILED" in capsys.readouterr().out
