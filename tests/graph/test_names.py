from __future__ import annotations

import pytest

from mari.contracts.graph import EntityType as T
from mari.graph.names import (
    entity_id,
    is_generic,
    is_mentioned,
    is_misspelling,
    is_other_version,
    name_key,
    preferred_name,
)


@pytest.mark.parametrize(
    ("type_", "a", "b"),
    [
        (T.DATASET, "MIMIC CXR database", "MIMIC-CXR"),
        (T.DATASET, "IU-Xray", "Indiana University Chest X-ray Collection"),
        (T.METRIC, "AUC", "area under the receiver operating characteristic curve"),
        (T.METRIC, "F1-score", "F1"),
        (T.TASK, "Radiology report generation", "medical report generation"),
        (T.MODEL, "GPT-4 with vision", "GPT-4V"),
    ],
)
def test_synonyms_share_an_id(type_: T, a: str, b: str) -> None:
    assert entity_id(type_, preferred_name(type_, a)) == entity_id(type_, preferred_name(type_, b))


@pytest.mark.parametrize(
    ("type_", "a", "b"),
    [
        (T.DATASET, "MIMIC-CXR", "MIMIC-CXR-JPG"),
        (T.DATASET, "ChestX-ray8", "ChestX-ray14"),
        (T.DATASET, "PMC-OA", "PMC Open Access Subset"),
        (T.MODEL, "GPT-4", "GPT-4V"),
        (T.MODEL, "Llama 3.1", "Llama 31"),
        (T.MODEL, "BERT", "BERT+"),
        (T.METRIC, "BLEU-1", "BLEU-4"),
        (T.METRIC, "F1", "Macro F1"),
        (T.METRIC, "AUROC", "AUPRC"),
    ],
)
def test_lookalikes_stay_apart(type_: T, a: str, b: str) -> None:
    assert name_key(type_, a) != name_key(type_, b)
    assert entity_id(type_, preferred_name(type_, a)) != entity_id(type_, preferred_name(type_, b))


@pytest.mark.parametrize("name", ["our model", "CNN", "large language models", "the internal dataset", "7", "x"])
def test_generic_names_are_not_nodes(name: str) -> None:
    assert is_generic(name.removeprefix("the "))


@pytest.mark.parametrize(
    ("name", "text", "expected"),
    [
        ("GIT", "digital images", False),
        ("GIT", "based on GIT.", True),
        ("GPT-4", "GPT-4V was used", False),
        ("GPT-4", "GPT-4.5 was used", False),
        ("GPT-4", "We used GPT-4.", True),
        ("MIMIC-CXR", "the MIMIC\u2010CXR data", True),
        ("MIMIC-CXR", "the MIMIC-\nCXR data", True),
        ("LLaVA-Med", "LLaVA-Med53 and others", True),
    ],
)
def test_mentions(name: str, text: str, expected: bool) -> None:
    assert is_mentioned([name], text) is expected


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        ("LLaMA", "LLaMA-2", True),
        ("GPT-4", "GPT-4o", True),
        ("Gemini 2.5 Pro", "Gemini 1.5 Pro", True),
        ("LLaVA", "LLaVA-Med", True),
        ("Swin", "Swin Transformer", False),
        ("GIT", "GenerativeImage2Text", False),
        ("Claude 4", "GPT 4", False),
        ("LLaVA Med", "LLaVA-Med", False),
    ],
)
def test_versions(a: str, b: str, expected: bool) -> None:
    assert is_other_version(T.MODEL, a, b) is is_other_version(T.MODEL, b, a) is expected


def test_only_long_names_can_be_misspelled() -> None:
    assert is_misspelling("PlaqueCapp", "PlaqueCap")
    assert not is_misspelling("CLIP", "BLIP")
    assert not is_misspelling("BraTS2020", "BraTS2021")
