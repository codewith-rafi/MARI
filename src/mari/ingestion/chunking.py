"""Split a paper into passages without losing where each character came from.

Body text is cut at sentence ends inside one section. With an embedding model, the cut falls where neighbouring
sentences are least alike (semantic chunking). Without one, it falls at the paragraph end nearest to the target length.
Captions and tables become chunks of their own.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from itertools import groupby

from pydantic import BaseModel, model_validator

from ..contracts.documents import (
    BODY_KINDS,
    Chunk,
    ChunkKind,
    ChunkSpan,
    DocumentElement,
    ElementKind,
    PageRegion,
    ParsedDocument,
)
from ..graph.reference_lists import entry_ranges, starts_entry

#: Given sentences, return the similarity of each one to the next (one value fewer than sentences).
NeighbourSimilarity = Callable[[Sequence[str]], Sequence[float]]

_TOKEN = re.compile(r"\w+|[^\w\s]")
_SENTENCE_END = re.compile(r"(?<=[.!?])[\"'\u201d\u2019)\]]*\s+(?=[\"'\u201c\u2018(\[]?[A-Z0-9])")
_ABBREVIATION = re.compile(
    r"(?:\b(?:e\.g|i\.e|et al|vs|cf|Figs?|Eqs?|Refs?|Tabs?|Dr|Prof|No|approx|resp|ca|Suppl)|\b[A-Z])\.$"
)


class ChunkSettings(BaseModel):
    """Lengths in estimated tokens. BGE-M3 accepts far longer input; short passages make citations precise."""

    min_tokens: int = 120
    target_tokens: int = 300
    max_tokens: int = 450

    @model_validator(mode="after")
    def _ordered(self) -> ChunkSettings:
        if not 0 < self.min_tokens <= self.target_tokens <= self.max_tokens:
            raise ValueError("chunk lengths must satisfy 0 < min <= target <= max")
        return self


def estimate_tokens(text: str) -> int:
    """Close to a multilingual tokenizer on scientific English, without having to download one."""
    return max(1, sum(1 + (len(word) - 1) // 6 for word in _TOKEN.findall(text)))


@dataclass(frozen=True)
class _Piece:
    """``text`` equals ``element text[start:end]``."""

    element: DocumentElement
    text: str
    start: int
    tokens: int
    ends_sentence: bool
    ends_element: bool


def split_sentences(text: str) -> list[tuple[int, int]]:
    """Character ranges of the sentences. Together they cover everything except the spaces between them."""
    ranges, start = [], 0
    for match in _SENTENCE_END.finditer(text):
        if _ABBREVIATION.search(text[start : match.start()]):
            continue
        end = match.start() + len(match.group().rstrip())
        ranges.append((start, end))
        start = match.end()
    if text[start:].strip():
        ranges.append((start, len(text)))
    return ranges


def _pieces(element: DocumentElement, limit: int) -> list[_Piece]:
    text = element.text
    if element.kind in (ElementKind.LIST, ElementKind.CODE):
        ranges = [(m.start(), m.end()) for m in re.finditer(r"[^\n]*\S[^\n]*", text)]
    elif element.kind is ElementKind.REFERENCE:
        ranges = entry_ranges(text)
    else:
        ranges = split_sentences(text)
    cut: list[tuple[int, int, bool]] = []
    for start, end in ranges:
        while estimate_tokens(text[start:end]) > limit:  # a run-on "sentence": cut it at a space
            stop, used = start, 0
            for word in re.finditer(r"\S+\s*", text[start:end]):
                used += estimate_tokens(word.group())
                if used > limit and stop > start:
                    break
                stop = start + word.end()
            if stop >= end or stop == start:
                break
            cut.append((start, start + len(text[start:stop].rstrip()), False))
            start = stop
        cut.append((start, end, True))
    pieces = []
    for number, (start, end, whole) in enumerate(cut):
        body = text[start:end]
        last = number == len(cut) - 1
        ends = whole and (not last or bool(re.search(r"[.!?:;][\"'\u201d\u2019)\]]*\s*$", body)))
        pieces.append(_Piece(element, body, start, estimate_tokens(body), ends, last))
    return pieces


def _choose_cut(pieces: list[_Piece], similarity: Sequence[float] | None, settings: ChunkSettings) -> int:
    """How many of ``pieces`` go into the next chunk."""
    total, options = 0, []
    for number, piece in enumerate(pieces, 1):
        total += piece.tokens
        if total > settings.max_tokens and number > 1:
            break
        options.append((number, total))
    else:
        return len(pieces)
    remaining = sum(p.tokens for p in pieces)
    good = [
        (number, size)
        for number, size in options
        if size >= settings.min_tokens
        and pieces[number - 1].ends_sentence
        and remaining - size >= settings.min_tokens // 2  # do not leave a scrap behind
    ]
    if not good:
        return options[-1][0]
    if similarity is not None:
        return min(good, key=lambda o: (similarity[o[0] - 1], abs(o[1] - settings.target_tokens)))[0]
    return min(
        good,
        key=lambda o: abs(o[1] - settings.target_tokens) + (0 if pieces[o[0] - 1].ends_element else 80),
    )[0]


def _assemble(pieces: list[_Piece]) -> tuple[str, list[ChunkSpan]]:
    text, spans = "", []
    for _, group in groupby(pieces, key=lambda p: p.element.element_id):
        run = list(group)
        element = run[0].element
        # Copy the source text as it stands, including the spaces between its sentences.
        body = element.text[run[0].start : run[-1].start + len(run[-1].text)]
        if text:
            text += " " if element.continues_previous else "\n"
        spans.append(
            ChunkSpan(start=len(text), end=len(text) + len(body), element_id=element.element_id, region=element.region)
        )
        text += body
    return text, spans


def _table_parts(element: DocumentElement, settings: ChunkSettings) -> list[str]:
    """Long tables are split between rows. Every part starts with the column names, or its values would have none."""
    lines = [line for line in element.text.split("\n") if line.strip()]
    depth = len({cell.row for cell in element.table.cells if cell.is_header}) if element.table else 1
    header = lines[: max(depth, 1)]
    header_size = sum(map(estimate_tokens, header))
    if header_size > settings.max_tokens // 4 or " | " not in header[-1]:
        header, header_size = [], 0  # no column names, or too long to repeat
    parts: list[str] = []
    rows: list[str] = []
    size = 0
    for line in lines:
        tokens = estimate_tokens(line)
        if len(rows) > len(header) and size + tokens > settings.max_tokens:
            parts.append("\n".join(rows))
            rows, size = list(header), header_size
        rows.append(line)
        size += tokens
    return [*parts, "\n".join(rows)] if rows else parts


def _section(element: DocumentElement) -> tuple[str, ...]:
    """The graph build skips "References", so entries get that name also where the paper prints no such heading."""
    return ("References",) if element.kind is ElementKind.REFERENCE else tuple(element.section_path)


def chunk_document(
    document: ParsedDocument, settings: ChunkSettings | None = None, similarity: NeighbourSimilarity | None = None
) -> list[Chunk]:
    """Chunks in reading order. Page furniture is left out.

    Reference lists get chunks of their own under the section "References". Search has to see them, because the graph
    knows the citations from the manifest and would otherwise win questions about them only for lack of text.
    """
    settings = settings or ChunkSettings()
    drafts: list[tuple[int, ChunkKind, str, list[ChunkSpan], DocumentElement]] = []

    body = [e for e in document.elements if e.kind in BODY_KINDS and e.text.strip()]
    for _, group in groupby(body, key=_section):
        pieces = [piece for element in group for piece in _pieces(element, settings.max_tokens)]
        for number, following in enumerate(pieces[1:]):  # an entry may continue in the next column or on the next page
            if following.element.kind is ElementKind.REFERENCE and following.start == 0:
                complete = starts_entry(following.text)
                pieces[number] = replace(pieces[number], ends_sentence=complete, ends_element=complete)
        scores = list(similarity([p.text for p in pieces])) if similarity and len(pieces) > 1 else None
        while pieces:
            count = _choose_cut(pieces, scores, settings)
            text, spans = _assemble(pieces[:count])
            drafts.append((pieces[0].element.order, ChunkKind.TEXT, text, spans, pieces[0].element))
            pieces = pieces[count:]
            scores = scores[count:] if scores is not None else None

    for element in document.elements:
        if element.kind not in (ElementKind.FIGURE, ElementKind.TABLE):
            continue
        if element.caption:
            where: PageRegion = element.caption_region or element.region
            text = element.caption
            spans = [ChunkSpan(start=0, end=len(text), element_id=element.element_id, region=where)]
            drafts.append((element.order, ChunkKind.CAPTION, text, spans, element))
        if element.kind is ElementKind.TABLE and element.text.strip():
            for text in _table_parts(element, settings):
                spans = [ChunkSpan(start=0, end=len(text), element_id=element.element_id, region=element.region)]
                drafts.append((element.order, ChunkKind.TABLE_TEXT, text, spans, element))

    drafts.sort(key=lambda draft: draft[0])  # stable, so the parts of one element keep their order
    return [
        Chunk(
            chunk_id=f"{document.paper_id}-c{number:04d}",
            paper_id=document.paper_id,
            kind=kind,
            order=number,
            text=text,
            section_path=list(_section(element)),
            label=element.label,
            token_count=estimate_tokens(text),
            spans=spans,
        )
        for number, (_, kind, text, spans, element) in enumerate(drafts)
    ]
