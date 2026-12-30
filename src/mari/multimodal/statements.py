"""What a sentence says about one thing: 'AUCs of 0.90 at Bedford and 0.85 at Yeovil' gives Yeovil 0.85, not 0.90.

Written to stay silent. A sentence that compares, or lists names and values apart from each other, gives nothing.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from .numbers import Number, numbers_in
from .sentences import REFERENCE, word_set

#: Words that say what kind of thing a name is, not which one. Sides such as 'left' name a part of the body here.
_FILLER = word_set(
    "a an the of on in for and or to by at as is was were are be vs model models method methods value values score "
    "scores result results performance bar line point curve using its"
)
_PANEL = re.compile(
    r"^\s*\(?[a-h]\)\s*|\((?:panel\s+)?[a-h]\)|\b(?:sub)?(?:panel|plot|figure)\s+\(?[a-h1-9]\b\)?"
    r"|\b(?:left|right|top|bottom|upper|lower|middle)\s+(?:panel|plot|chart|graph)\b",
    re.IGNORECASE,
)
_TOKEN = re.compile(r"[\w.%@]+(?:[-/+][\w.%@]+)*")
#: 'GPT-4 Turbo' is not GPT-4.
_VARIANTS = word_set("turbo mini nano micro tiny small base large huge giant pro plus max ultra flash lite med")
_COMPARES = re.compile(
    r"\b(?:than|versus|vs|compared|outperform\w*|exceed\w*|surpass\w*|respectively|differences?|improvements?|gains?|range[sd]?|ranging|between)\b",
    re.IGNORECASE,
)
_CONTRAST = re.compile(r"\s*[;,]?\s+\b(?:but|while|whereas|although|though|however)\b\s+", re.IGNORECASE)
_NEGATION = re.compile(r"\b(?:not|no|never|neither|nor|cannot|without)\b|n't\b", re.IGNORECASE)
_BRACKET = re.compile(r"[(\[]([^()\[\]]*)[)\]]")


@dataclass(frozen=True)
class Statement:
    value: Number
    also: tuple[Number, ...]
    """Further numbers that belong to the value, such as the bounds of its interval."""


@dataclass(frozen=True)
class _Clause:
    words: frozenset[str]
    remarks: frozenset[str]
    statement: Statement | None
    has_number: bool


def identity(name: str) -> frozenset[str]:
    """The words of a name that a sentence has to contain to be about the same thing."""
    return frozenset(word for _, words in _tokens(_PANEL.sub(" ", name)) for word in words) - _FILLER


def without_levels(text: str) -> str:
    """Drop confidence levels: the 95 in '95% CI' is not part of a result."""
    return re.sub(r"\b9[059]\s?%\s*-?\s*(?=CI|confidence)", " ", text)


def results_in(sentence: str) -> list[Number]:
    """Numbers that can be results: not figure numbers, citations, years, p-values, limits or confidence levels."""
    text = REFERENCE.sub(" ", sentence)
    text = re.sub(r"\[[\d,\s\u2013-]+\]", " ", text)
    text = re.sub(r"\b[pP]s?\s*=\s*[\d.]+", " ", text)
    text = re.sub(
        r"(?:[<>≤≥]\s*=?|@|\b[Ss]ections?|\b[Ee]q\.)\s*[\d.]+\s?%?", " ", text
    )  # limits, 'P@5', 'Section 3.1'
    text = re.sub(r"\b\d+-(?=[A-Za-z])", " ", text)  # 5-shot
    text = without_levels(text)
    return [n for n in numbers_in(text) if not (n.decimals == 0 and not n.percent and 1950 <= n.value <= 2035)]


def stated_value(sentence: str, wanted: frozenset[str]) -> Statement | None:
    """The one value that the sentence gives for the thing called ``wanted``, or None when that is not certain."""
    if not wanted or _COMPARES.search(sentence):
        return None
    found = [s for part in _CONTRAST.split(sentence) if (s := _in_part(part, wanted)) is not None]
    return found[0] if len(found) == 1 else None


def states_word(sentence: str, wanted: frozenset[str], word: re.Pattern[str]) -> bool:
    """Whether one clause names the thing and uses the word, without 'not'."""
    if not wanted or _COMPARES.search(sentence):
        return False
    return any(
        word.search(_folded(clause)) and wanted <= _clause(clause, wanted).words and not _NEGATION.search(clause)
        for part in _CONTRAST.split(sentence)
        for clause in _split(part)
    )


def _in_part(part: str, wanted: frozenset[str]) -> Statement | None:
    clauses = [_clause(text, wanted) for text in _split(part)]
    places = [index for index, clause in enumerate(clauses) if clause.has_number]
    if not places:
        return None
    before = frozenset[str]().union(*(clause.words for clause in clauses[: places[0]]))
    first = clauses[places[0]].words
    fitting = []
    for index in places:
        clause = clauses[index]
        # 'AUCs of 0.90 at Bedford, 0.85 at Yeovil': the second value is an AUC too.
        shared = before if index == places[0] else before | first
        if clause.words & wanted and wanted <= clause.words | shared and not clause.remarks - wanted - _FILLER:
            fitting.append(clause)
    most = max((len(clause.words & wanted) for clause in fitting), default=0)
    best = [clause for clause in fitting if len(clause.words & wanted) == most]
    return best[0].statement if len(best) == 1 else None


def _split(text: str) -> list[str]:
    """Clauses, split at commas and 'and' outside brackets."""
    hidden = _BRACKET.sub(lambda m: "\x00" * len(m[0]), text)
    ends = [(m.start(), m.end()) for m in re.finditer(r"[,;:]\s+(?:and\s+)?|\s+and\s+", hidden)]
    starts = [0, *(end for _, end in ends)]
    return [text[a:b] for a, b in zip(starts, [*(start for start, _ in ends), len(text)], strict=True)]


def _clause(text: str, wanted: frozenset[str]) -> _Clause:
    inside = [match[1] for match in _BRACKET.finditer(text)]
    outside = _BRACKET.sub(" ", text)
    results = _values_of(outside, wanted)
    bounds = [number for part in inside for number in results_in(part)]
    statement = None
    if len(results) == 1:
        statement = Statement(results[0], tuple(bounds))
    elif not results and len(bounds) == 1:
        statement = Statement(bounds[0], ())
    remarks = frozenset(word for part in inside if not numbers_in(part) for _, words in _tokens(part) for word in words)
    return _Clause(_named(outside, wanted) | remarks, remarks, statement, bool(results or bounds))


def _values_of(text: str, wanted: frozenset[str]) -> list[Number]:
    text = re.sub(r"(?:±|\+/-)\s*[\d.]+\s?%?", " ", text)
    text = re.sub(r"\bby\s+[\d.]+\s?%?", " ", text)  # a difference
    return [number for number in results_in(text) if number.text not in wanted]


def _named(text: str, wanted: frozenset[str]) -> frozenset[str]:
    """Words of the text. Part of a longer name does not count: 'LLaVA-Med' is not LLaVA."""
    tokens = _tokens(text)
    found: set[str] = set()
    for index, (_, words) in enumerate(tokens):
        following = tokens[index + 1][0].casefold() if index + 1 < len(tokens) else ""
        if len(words) > 1 and not words <= wanted | _FILLER:
            continue
        if following in _VARIANTS and following not in wanted:
            continue
        found |= words
    return frozenset(found)


def _tokens(text: str) -> list[tuple[str, frozenset[str]]]:
    text = re.sub(r"[\u2010-\u2015\u2212]", "-", unicodedata.normalize("NFKC", text))
    found = []
    for match in _TOKEN.finditer(text):
        token = match[0].strip(".")
        words = frozenset(_word(part.strip("._")) for part in re.split(r"[-/+]", token) if part.strip("._"))
        if words:
            found.append((token, words))
    return found


def _word(text: str) -> str:
    if len(text) == 1:
        return text  # 'Model A' keeps its letter, and is not the article 'a'
    folded = text.casefold()
    plural = len(folded) >= 4 and folded.isalpha() and folded.endswith("s") and not folded.endswith("ss")
    return folded[:-1] if plural else folded


def _folded(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())
