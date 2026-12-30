"""Text around the claims: headings, table labels and the reason for a missing answer.

Only claims are checked against the papers, so nothing else may state something new. What does not repeat a claim, the
question or a printed source is replaced or dropped. No model is involved.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from ..contracts.agents import DraftReport
from ..contracts.evidence import normalise_for_match
from ..contracts.report import CellState, Claim, ComparisonCell, ComparisonRow, ComparisonTable, ReportSection
from .checks import numbers_in, unprinted_numbers
from .evidence_pack import EvidencePack

_SMALL_WORDS = frozenset(
    re.findall(
        r"\w+",
        """
    a an the of on in for and or to with by at as is are was were be it its this that these those from into per
    via vs versus than both each what which how why who does do did can not no any all their
    """,
    )
)
#: Words that say nothing about a paper.
_NEUTRAL = frozenset(
    re.findall(
        r"\w+",
        """
    answer answers result results finding findings overview summary background context introduction conclusion
    conclusions detail details limitation limitations limits gap gaps research possible open question questions
    comparison comparisons compare compared difference differences similarity similarities main key other
    further additional related more general direct short data dataset datasets model models method methods
    approach approaches architecture design training train evaluation performance metric metrics score scores
    value values task tasks setup setting settings paper papers study studies evidence reported report figure
    figures table tables text caveat caveats note notes scope added after review across between
    """,
    )
)


def _words(text: str) -> list[str]:
    found = re.findall(r"[^\W_]+(?:\.\d+)*", normalise_for_match(text))
    return [w for w in found if w not in _SMALL_WORDS]


def _stem(word: str) -> str:
    """'trained' and 'training' are the same word."""
    return re.sub(r"(?:ings?|ed|es|s|ers?|ions?)$", "", word) if len(word) >= 6 and word.isalpha() else word


class Known:
    """The words of some texts, tolerant of spelling such as 'CheXagent-8B' and 'CheXagent 8B'."""

    def __init__(self, *texts: str) -> None:
        self._words = {w for text in texts for w in _words(text)}
        self._squashed = " ".join(re.sub(r"[\W_]", "", normalise_for_match(text)) for text in texts)
        self._stems = {_stem(w) for w in self._words}

    def has(self, word: str) -> bool:
        if word in self._words or (len(word) > 3 and word in self._squashed):
            return True
        return _stem(word) in self._stems

    def has_all(self, text: str) -> bool:
        return all(self.has(word) for word in _words(text))


def names_in(text: str) -> list[str]:
    """Words that look like a name: with a digit, a capital inside, or a capital that does not start the sentence."""
    names = []
    for match in re.finditer(r"[^\W_][\w.+-]*", text):
        word, before = match[0].rstrip(".-"), text[: match.start()].rstrip()
        starts = not before or before[-1] in ".:!?"
        if any(c.isdigit() for c in word) or any(c.isupper() for c in word[1:]) or (word[0].isupper() and not starts):
            names.append(word)
    return [name for name in names if len(name) > 1]


def _names_are_known(text: str, known: Known) -> bool:
    return all(known.has_all(name) for name in names_in(text))


def _heading_is_safe(heading: str, texts: Sequence[str]) -> bool:
    if unprinted_numbers(heading, *texts):
        return False
    known = Known(*texts)
    return all(word in _NEUTRAL or known.has(word) for word in _words(heading))


_CLAUSE_END = re.compile(r"\s*(?:[;:]|,\s*(?:but|although|though|while|whereas|and)\b|\b(?:but|although|whereas)\b)\s*")
_NEGATIVE = re.compile(
    r"\b(?:no|not|none|nothing|never|neither|nor|without|lacks?|lacking|missing|absent|only)\b|n't", re.I
)


def _asserts_nothing_new(sentence: str, known: Known) -> bool:
    """Naming what the papers lack is the purpose of a reason. Saying something about an unknown name is not."""
    return all(_NEGATIVE.search(c) or _names_are_known(c, known) for c in _CLAUSE_END.split(sentence))


def safe_reason(text: str | None, question: str, *sources: str) -> str | None:
    """Keep the sentences that give no value and say nothing new about a name. Nothing else checks this text."""
    known = Known(question, *sources)
    kept = [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+", (text or "").strip())
        if sentence.strip()
        and not unprinted_numbers(" ".join(n.text for n in numbers_in(sentence)), question)
        and _asserts_nothing_new(sentence, known)
    ]
    return " ".join(kept) or None


def _cell(
    cell: ComparisonCell, claim: Claim | None, subject: str, column: str, sources: Sequence[str]
) -> ComparisonCell:
    """A cell is read together with its row and column, so all three have to fit. Otherwise show the claim."""
    if claim is None:
        return cell
    own = Known(claim.text)
    fits = (
        not unprinted_numbers(cell.text, claim.text)
        and own.has_all(cell.text)
        and own.has_all(subject)
        and _names_are_known(column, Known(claim.text, *sources))
    )
    return cell if fits else cell.model_copy(update={"text": claim.text})


def _table(
    table: ComparisonTable, claims: dict[str, Claim], pack: EvidencePack, texts: Sequence[str]
) -> ComparisonTable | None:
    everything = Known(*texts)
    columns = [n for n, column in enumerate(table.columns) if not unprinted_numbers(column, *texts)]
    rows = []
    for row in table.rows:
        cells = []
        for n in columns:
            cell = row.cells[n]
            claim = claims.get(cell.claim_id or "")
            cited = [pack.by_id[e] for e in claim.evidence_ids if e in pack.by_id] if claim else []
            # A row can also stand for a whole paper.
            subject = "" if row.subject.strip() in {r.paper_id for r in cited} else row.subject
            cells.append(_cell(cell, claim, subject, table.columns[n], [r.quote for r in cited]))
        if any(c.state is CellState.VALUE for c in cells) and everything.has_all(row.subject):
            rows.append(ComparisonRow(subject=row.subject, paper_id=row.paper_id, cells=cells))
    if not rows:
        return None
    stated = [claims[c.claim_id].text for row in rows for c in row.cells if c.claim_id]
    title = table.title if _heading_is_safe(table.title, stated) else "Comparison"
    return ComparisonTable(title=title, columns=[table.columns[n] for n in columns], rows=rows)


def tidy(draft: DraftReport, question: str, pack: EvidencePack) -> DraftReport:
    """Replace every label that says more than the claims below it. No claim is lost or changed."""
    claims = {c.claim_id: c for c in draft.claims}
    texts = [question, *(c.text for c in draft.claims)]
    texts += [f"{r.paper_id} {r.locator.label or ''} {r.quote}" for r in pack.records]
    tables = [t for table in draft.tables if (t := _table(table, claims, pack, texts)) is not None]
    sections = []
    for section in draft.sections:
        stated = [question, *(claims[c].text for c in section.claim_ids)]
        fallback = "Further findings" if sections else "Answer"
        heading = section.heading if _heading_is_safe(section.heading, stated) else fallback
        sections.append(
            ReportSection(
                heading=heading or ("Further findings" if sections else "Answer"), claim_ids=section.claim_ids
            )
        )
    shown = {c for s in sections for c in s.claim_ids}
    shown |= {cell.claim_id for table in tables for row in table.rows for cell in row.cells if cell.claim_id}
    if rest := [c for c in claims if c not in shown]:
        sections.append(ReportSection(heading="Other findings" if sections else "Answer", claim_ids=rest))
    return draft.model_copy(update={"sections": sections, "tables": tables})
