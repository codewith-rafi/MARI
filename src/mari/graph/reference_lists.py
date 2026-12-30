"""Recognising reference lists, so that the graph is not built from the titles of other people's papers.

Ingestion puts the lists it recognises under the section "References". Many papers print no such heading, or the parser
misses it, and then a part of the list can still arrive as ordinary text.

Search keeps these passages on purpose. They answer questions such as "which papers cite X", and if only the graph could
see citations, its benefit in the experiments would come from hiding text from the other conditions.
"""

from __future__ import annotations

import re
from itertools import pairwise

from ..contracts.documents import Chunk, ChunkKind

_NUMBER = r"^\W*(?:\d{1,3}[.\])]*\s*)?"
_SURNAME = r"[A-Z][\w'’\-]+(?: [A-Z][\w'’\-]+)?"
_STARTS_WITH_AUTHOR = re.compile(
    rf"{_NUMBER}(?:(?:van|de|der|von|den|el|al) )*"
    rf"(?:{_SURNAME},? (?:[A-Z]\b\.?[ -]?){{1,3}}(?=\W|$)|(?:[A-Z]\.[ -]?){{1,3}} ?{_SURNAME}[, ]|{_SURNAME},? et al)"
)
_NUMBERED_FULL_NAMES = re.compile(rf"^\W*\d{{1,3}}[.\])]*\s*{_SURNAME}(?: [A-Z]\.?)?(?: [A-Z][\w'’\-]+)?,")
_YEAR = re.compile(r"\b(?:19|20)\d\d[a-z]?\b")
_SOURCE = re.compile(
    r"\bet al\b|\d+\s*(?:\(\d+\))?\s*[:,]\s*[eE]?\d+|\bdoi\b|arxiv|\bProc\.|\bIn:|https?:|\bpp?\.|Conference|\bJ\. |"
    r"CrossRef",
    re.IGNORECASE,
)
#: Entries that the parser ran together: before '26. Ramesh', and after the links that some publishers add.
BOUNDARY = re.compile(
    r"\n|(?:(?<=[.)\]])\s*|(?<=\d)\s+|(?<=\b(?:19|20)\d\d))(?=\[?\d{1,3}\]?\.\s+[A-Z])|"
    r"(?<=\[CrossRef\]) (?!\[)|(?<=\[PubMed\]) (?!\[)"
)
_FRAGMENT_CHARS = 60
_PROSE = re.compile(r"\b(?:we|our|this study|this work|these)\b", re.IGNORECASE)


def starts_entry(text: str) -> bool:
    """Whether a new entry begins here, rather than the rest of the one before."""
    return bool(
        re.match(r"\W*\d{1,3}[.\])]", text) or _STARTS_WITH_AUTHOR.match(text) or _NUMBERED_FULL_NAMES.match(text)
    )


def entry_ranges(text: str) -> list[tuple[int, int]]:
    """Character ranges of the entries that the parser ran together."""
    cuts = [0, *(match.end() for match in BOUNDARY.finditer(text)), len(text)]
    ranges = []
    for start, end in pairwise(cuts):
        body = text[start:end]
        if body.strip():
            ranges.append((start + len(body) - len(body.lstrip()), start + len(body.rstrip())))
    return ranges


def is_entry(part: str) -> bool:
    starts_well = _STARTS_WITH_AUTHOR.match(part) or _NUMBERED_FULL_NAMES.match(part)
    return bool(len(part) < 900 and starts_well and _YEAR.search(part) and not _PROSE.search(part))


def is_rest_of_entry(part: str) -> bool:
    return bool(_YEAR.search(part) and _SOURCE.search(part) and not _PROSE.search(part))


def is_from_reference(text: str, start: int, end: int) -> bool:
    """Whether ``text[start:end]`` lies in reference entries only. Covers passages that mix entries with other text."""
    at, touched = 0, []
    for part in BOUNDARY.split(text):
        at = text.index(part, at)
        if part.strip() and at < end and at + len(part) > start:
            touched.append(part)
        at += len(part)
    return bool(touched) and all(is_entry(part) for part in touched)


def is_reference_list(chunk: Chunk) -> bool:
    """At least two entries and next to nothing else. A passage that also holds ordinary text is kept whole."""
    if chunk.kind is not ChunkKind.TEXT:
        return False
    parts = [part for part in BOUNDARY.split(chunk.text) if part.strip()]
    entries = [part for part in parts if is_entry(part)]
    other = sum(len(p) for p in parts if len(p) > _FRAGMENT_CHARS and not is_entry(p) and not is_rest_of_entry(p))
    return len(entries) >= 2 and 10 * other <= len(chunk.text)
