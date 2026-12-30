"""Deciding when two spellings are the same thing, and whether a name is printed in a passage.

Everything here is deterministic. It prefers leaving two nodes apart to joining things that differ, because a wrong
merge creates false cross-paper paths, while a missed one only hides a true path.
"""

from __future__ import annotations

import difflib
import re
import unicodedata
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path

import yaml

from ..contracts.evidence import normalise_for_match
from ..contracts.graph import EntityType, GraphEntity

_ALIASES_FILE = Path(__file__).with_name("aliases.yaml")
_TRAILING = {
    EntityType.DATASET: re.compile(r"\s+(data\s?sets?|databases?|corpus|benchmarks?|cohorts?)$", re.IGNORECASE),
    EntityType.MODEL: re.compile(r"\s+(models?|networks?|architectures?)$", re.IGNORECASE),
    EntityType.METRIC: re.compile(r"[\s-]+(scores?|metrics?|values?)$", re.IGNORECASE),
    EntityType.TASK: re.compile(r"\s+tasks?$", re.IGNORECASE),
}
_GREEK = str.maketrans({"α": "alpha", "β": "beta", "γ": "gamma", "κ": "kappa", "μ": "mu", "ρ": "rho", "τ": "tau"})

#: Words that describe a kind of thing. As a node they would connect papers that have nothing in common.
_GENERIC = frozenset(
    re.sub(r"\W", "", name)
    for name in """
    model|models|our model|our method|ours|proposed|proposed model|proposed method|the proposed model|baseline|baselines
    baseline model|state of the art|sota|deep learning|machine learning|neural network|deep neural network|ai|ai model
    llm|llms|large language model|large language models|vlm|vlms|vision language model|vision language models|lmm|mllm
    multimodal large language model|foundation model|foundation models|transformer|transformers|cnn|cnns|encoder|decoder
    image encoder|text encoder|vision encoder|visual encoder|language model|language models|radiologist|radiologists
    convolutional neural network|pretrained model|dataset|datasets|our dataset|data|training set|training data|test set
    validation set|test data|internal dataset|external dataset|internal test set|external test set|private dataset
    in house dataset|public dataset|held out test set|testing set|images|reports|score|metric|metrics|performance|result
    results|value|values|p value|task|tasks|method|methods|approach|framework|system|human|humans|expert|experts
    """.replace("\n", "|").split("|")
    if name.strip()
)


def _fold(name: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", name).translate(_GREEK).split()).strip(" .,;:'\"")


def _strip_kind(type_: EntityType, name: str) -> str:
    pattern = _TRAILING.get(type_)
    shorter = pattern.sub("", name) if pattern else name
    return shorter or name


def name_key(type_: EntityType, name: str) -> str:
    """Two names with the same key are the same entity. '+', '@' and a point between digits carry meaning."""
    text = _strip_kind(type_, _fold(name)).casefold()
    text = re.sub(r"^(the|a|an)\s+", "", text)
    text = re.sub(r"(?<!\d)\.|\.(?!\d)", "", text)
    return re.sub(r"[^\w.+@]|_", "", text)


@lru_cache
def _known() -> dict[tuple[EntityType, str], str]:
    table: dict[tuple[EntityType, str], str] = {}
    for type_name, groups in yaml.safe_load(_ALIASES_FILE.read_text(encoding="utf-8")).items():
        type_ = EntityType(type_name)
        for preferred, aliases in groups.items():
            for spelling in (preferred, *aliases):
                key = (type_, name_key(type_, spelling))
                if table.setdefault(key, preferred) != preferred:
                    raise ValueError(f"aliases.yaml gives '{spelling}' two meanings")
    return table


def preferred_name(type_: EntityType, name: str) -> str:
    known = _known().get((type_, name_key(type_, name)))
    return known or _strip_kind(type_, _fold(name))


#: Words that say what kind of thing a name is, not which one: 'Swin Transformer' is 'Swin'.
_KIND_WORD = re.compile(
    r"models?|networks?|architecture|transformer|datasets?|database|corpus|benchmark|cohort|challenge|scores?|metric"
)
_WORD = re.compile(r"\d+(?:\.\d+)*[^\W\d_]*|[^\W\d_]+|\+")
_TYPO_MIN_CHARS = 8
_TYPO_RATIO = 0.92


def _words(name: str) -> list[str]:
    words = _WORD.findall(_fold(name).casefold())
    return [word for word in words if not _KIND_WORD.fullmatch(word)] or words


def is_other_version(type_: EntityType, a: str, b: str) -> bool:
    """Whether two names look alike but one has a number or a word that the other lacks.

    'LLaMA' and 'LLaMA-2', 'GPT-4' and 'GPT-4o', 'LLaVA' and 'LLaVA-Med'. An abbreviation and its long form have too
    little in common to count.
    """
    if name_key(type_, a) == name_key(type_, b):
        return False
    first, second = _words(a), _words(b)
    glued, other = "".join(first), "".join(second)
    if glued == other:
        return False
    if glued in other or other in glued:
        return True
    shared, extra = set(first) & set(second), set(first) ^ set(second)
    return any(word[0].isalpha() for word in shared) and any(word[0].isdigit() for word in extra)


def is_misspelling(a: str, b: str) -> bool:
    """One slip in a long name. In a short one a single letter is the difference between CLIP and BLIP."""
    first, second = _words(a), _words(b)
    return len(first) == len(second) and all(
        x == y
        or (
            x.isalpha()
            and y.isalpha()
            and min(len(x), len(y)) >= _TYPO_MIN_CHARS
            and difflib.SequenceMatcher(None, x, y, autojunk=False).ratio() >= _TYPO_RATIO
        )
        for x, y in zip(first, second, strict=True)
    )


def entity_id(type_: EntityType, preferred: str) -> str:
    spelled = preferred.translate(_GREEK).replace("+", " plus ").replace("@", " at ")
    return GraphEntity.make_id(type_, spelled)


def is_generic(name: str) -> bool:
    key = re.sub(r"\W|_", "", _fold(name).casefold())
    return len(key) < 2 or key.isdigit() or key in _GENERIC


@lru_cache(maxsize=20_000)
def _mention_pattern(name: str) -> re.Pattern[str] | None:
    parts = re.findall(r"[^\W_]+|\+", normalise_for_match(name))
    if not parts:
        return None
    # A citation number printed as a superscript ends up glued to the name: 'LLaVA-Med53'. That is only safe to skip
    # after a letter, because 'GPT-424' could be GPT-4 with reference 24 or something else.
    tail = r"(?:s|\d{1,3}(?:[,-]\d{1,3})*)?" if parts[-1][-1].isalpha() else ""
    return re.compile(r"(?<![^\W_])" + r"[\W_]*".join(re.escape(part) for part in parts) + tail + r"(?![^\W_])(?!\.\d)")


def is_mentioned(names: Iterable[str], text: str) -> bool:
    """Whether any of the names is printed in the text as a whole word: 'GIT' is not in 'digital'."""
    haystack = normalise_for_match(text)
    return any((pattern := _mention_pattern(name)) and pattern.search(haystack) for name in names)


def without_names(names: Iterable[str], text: str) -> str:
    """The text, in the form used for matching, with every printed form of the names cut out."""
    text = normalise_for_match(text)
    for name in sorted(names, key=len, reverse=True):
        if pattern := _mention_pattern(name):
            text = pattern.sub(" \u00a6 ", text)
    return text
