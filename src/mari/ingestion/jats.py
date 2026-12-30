"""Measure parsing quality against the publisher's own XML.

PMC supplies each paper as JATS XML as well as PDF. The XML has no page numbers, so it cannot replace PDF parsing,
but it says exactly which figures, tables and paragraphs a paper contains.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

from pydantic import BaseModel

from ..contracts.documents import Chunk, ParsedDocument
from ..contracts.labels import parse_label
from .pdf import tokens


class ParseQuality(BaseModel):
    paper_id: str
    figures_expected: int
    figures_found: int
    tables_expected: int
    tables_found: int
    captions_checked: int
    captions_correct: int
    paragraphs_expected: int
    paragraphs_found: int
    missing: list[str] = []


#: Not running text: formulas are stored as LaTeX source, and some journals put floats inside paragraphs.
_NOT_PROSE = {"tex-math", "math", "disp-formula", "fig", "fig-group", "table-wrap", "alternatives"}


def _text(node: ET.Element | None) -> str:
    return " ".join("".join(node.itertext()).split()) if node is not None else ""


def _prose(node: ET.Element) -> str:
    def walk(part: ET.Element) -> Iterator[str]:
        yield part.text or ""
        for child in part:
            if child.tag.rpartition("}")[2] not in _NOT_PROSE:
                yield from walk(child)
            yield child.tail or ""

    return " ".join("".join(walk(node)).split())


def _shingles(words: list[str], size: int = 4) -> set[tuple[str, ...]]:
    return {tuple(words[i : i + size]) for i in range(max(len(words) - size + 1, 0))}


def _coverage(text: str, known: set[tuple[str, ...]]) -> float:
    wanted = _shingles(tokens(text))
    return len(wanted & known) / len(wanted) if wanted else 1.0


def _word_recall(text: str, found: str) -> float:
    """Fairer than ``_coverage`` for one short sentence, where a single ligature would spoil most word groups."""
    wanted = Counter(tokens(text))
    return (wanted & Counter(tokens(found))).total() / wanted.total() if wanted else 1.0


def _expected_labels(root: ET.Element, tag: str, word: str) -> dict[str, str]:
    """Label to caption. Items without a printed label cannot be matched, so they are not counted."""
    found = {}
    body = [root.find("body"), root.find("floats-group"), root.find("back")]
    for node in (n for part in body if part is not None for n in part.iter(tag)):
        printed = _text(node.find("label"))
        label = parse_label(printed) or (parse_label(f"{word} {printed}") if printed else None)
        if label:
            found.setdefault(label.casefold(), _text(node.find("caption")))
    return found


def compare_with_xml(document: ParsedDocument, chunks: list[Chunk], xml: Path) -> ParseQuality:
    root = ET.parse(xml).getroot()
    result = {"figure": [0, 0], "table": [0, 0]}
    captions = [0, 0]
    missing = []
    for tag, word in (("fig", "Figure"), ("table-wrap", "Table")):
        kind = word.lower()
        elements = {e.label.casefold(): e for e in document.elements if e.label and e.kind.value == kind}
        for label, caption in _expected_labels(root, tag, word).items():
            result[kind][0] += 1
            element = elements.get(label)
            if element is None:
                missing.append(label)
                continue
            result[kind][1] += 1
            if len(tokens(caption)) >= 5:
                captions[0] += 1
                captions[1] += _word_recall(caption, element.caption or "") >= 0.85

    known = _shingles(tokens(" ".join(c.text for c in chunks)))
    # Lists sit inside paragraphs in some journals; every paragraph is judged on its own words only.
    body = root.find("body")
    skip = {id(p) for tag in ("fig", "table-wrap", "disp-formula") for n in root.iter(tag) for p in n.iter("p")}
    paragraphs = [_prose(p) for p in (body.iter("p") if body is not None else []) if id(p) not in skip]
    paragraphs = [p for p in paragraphs if len(re.findall(r"\w+", p)) >= 15]
    return ParseQuality(
        paper_id=document.paper_id,
        figures_expected=result["figure"][0],
        figures_found=result["figure"][1],
        tables_expected=result["table"][0],
        tables_found=result["table"][1],
        captions_checked=captions[0],
        captions_correct=captions[1],
        paragraphs_expected=len(paragraphs),
        paragraphs_found=sum(_coverage(p, known) >= 0.7 for p in paragraphs),
        missing=missing,
    )
