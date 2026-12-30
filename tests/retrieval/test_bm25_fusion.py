from __future__ import annotations

import pytest

from mari.retrieval.bm25 import BM25Encoder, tokenise
from mari.retrieval.fusion import reciprocal_rank_fusion


def test_every_spelling_of_a_compound_shares_a_token() -> None:
    spellings = ["MIMIC-CXR", "mimic\u2011cxr", "MIMICCXR"]
    assert all("mimiccxr" in tokenise(s) for s in spellings)
    assert {"mimic", "cxr"} <= set(tokenise("MIMIC-CXR")) & set(tokenise("MIMIC CXR"))


def test_numbers_survive_and_words_are_stemmed() -> None:
    assert tokenise("F1 of 0.81 on 2,427,475 images") == ["f1", "0.81", "2427475", "imag"]
    assert tokenise("trained") == tokenise("training")


def test_stop_word_query_is_empty() -> None:
    assert BM25Encoder.query("what is the").indices == []


def test_weight_follows_the_formula() -> None:
    encoder = BM25Encoder(average_length=2)
    terms = encoder.document("lung lung nodule nodule")
    assert terms.values == pytest.approx([2 * 2.2 / (2 + 1.2 * (0.25 + 0.75 * 4 / 2))] * 2)


def test_fusion_rewards_agreement_and_breaks_ties_by_id() -> None:
    fused = reciprocal_rank_fusion([["a", "b"], ["c", "b"]], k=60)
    assert [item for item, _ in fused] == ["b", "a", "c"]
    assert fused[0][1] == pytest.approx(2 / 62)
