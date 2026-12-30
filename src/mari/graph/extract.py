"""Finding candidate relationships with a language model.

The model proposes; code decides what it proposed. Quotations are located in the source and copied from there, names are
mapped to entities, and numbers are parsed here. Everything returned still has to pass ``verify``.
"""

from __future__ import annotations

import asyncio
import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field

from ..contracts.base import short_hash
from ..contracts.documents import Chunk, ChunkKind
from ..contracts.evidence import EvidenceRecord, normalise_for_match
from ..contracts.graph import (
    EdgeStatus,
    EntityType,
    ExtractionMethod,
    GraphEdge,
    GraphEntity,
    MetricResult,
    RelationType,
)
from ..contracts.trace import AgentRole, LLMUsage
from ..prompts import UNTRUSTED_NOTICE, Prompt, fence_tag, load_prompt
from ..providers.llm import ChatModel, ChatRequest, LLMError
from .names import entity_id, is_generic, is_mentioned, name_key, preferred_name
from .reference_lists import is_from_reference, is_reference_list

PROMPT_SET = "graph-v1"
_WINDOW_TOKENS = 3000
_OPENING_TOKENS = 8000
_MIN_QUOTE_CHARS = 12
_SKIPPED_SECTIONS = re.compile(
    r"^\W*[\d.]*\s*(references|bibliography|acknowledge?ments?|funding|author contributions?|contributors|ethics\b.*|"
    r"(conflicts?|competing|declaration) of? ?interests?.*|competing interests?|disclosures?|abbreviations|"
    r"(availability of )?(data|code)( and (data|code|materials?))?( availability)?( statement)?|(data|code) sharing.*|"
    r"supplementa(ry|l) (information|materials?|data)|additional information|publisher.s note|consent\b.*|"
    r"informed consent.*|declarations?|(authors?. )?contributions?|sources of funding|online content|"
    r"(credit )?author(ship)? contribution.*|references and notes)\W*$",
    re.IGNORECASE,
)
_SELF_REFERENCE = re.compile(r"^(our|the proposed|proposed|this|the present)\b.*|^(ours|the model|we)$", re.IGNORECASE)
#: Failures that will repeat for every paper, so the whole build should stop.
FATAL_CODES = frozenset({"no_api_key", "http_401", "http_402", "http_403", "http_404"})

NamedType = Literal["Model", "Dataset", "Task", "Metric"]


class FoundEntity(BaseModel):
    name: str
    type: NamedType
    aliases: list[str] = []
    introduced_here: bool = False
    passage: int
    quote: str


class PaperEntities(BaseModel):
    entities: list[FoundEntity] = []


class FoundRelation(BaseModel):
    relation: Literal["USES_MODEL", "TRAINED_ON", "EVALUATED_ON", "REPORTS_METRIC", "ADDRESSES_TASK", "COMPARES_WITH"]
    source: str = Field(description="A model name, or PAPER for USES_MODEL and ADDRESSES_TASK.")
    target: str
    passage: int
    quote: str
    value: str | None = Field(default=None, description="REPORTS_METRIC only: the number as printed.")
    dataset: str | None = None
    task: str | None = None
    split: str | None = None


class NamedThing(BaseModel):
    name: str
    type: NamedType


class FoundFinding(BaseModel):
    statement: str
    about: list[NamedThing] = []
    passage: int
    quote: str


class PassageFacts(BaseModel):
    relations: list[FoundRelation] = []
    findings: list[FoundFinding] = []


_TARGET_TYPE = {
    RelationType.USES_MODEL: EntityType.MODEL,
    RelationType.TRAINED_ON: EntityType.DATASET,
    RelationType.EVALUATED_ON: EntityType.DATASET,
    RelationType.REPORTS_METRIC: EntityType.METRIC,
    RelationType.ADDRESSES_TASK: EntityType.TASK,
    RelationType.COMPARES_WITH: EntityType.MODEL,
}
_PAPER_AS_SOURCE = frozenset({RelationType.USES_MODEL, RelationType.ADDRESSES_TASK})
_NUMBER = re.compile(r"[-+]?\d{1,3}(?:,\d{3})+(?:\.\d+)?|[-+]?\d*\.?\d+")


def paper_entity(paper_id: str, title: str) -> GraphEntity:
    return GraphEntity(
        entity_id=GraphEntity.make_id(EntityType.PAPER, paper_id),
        type=EntityType.PAPER,
        name=title,
        aliases=[paper_id],
        paper_ids=[paper_id],
    )


def _squash(text: str) -> tuple[str, list[int]]:
    """Letters and digits only, with the position each came from."""
    characters, positions = [], []
    for index, character in enumerate(text):
        for folded in unicodedata.normalize("NFKC", character).casefold():
            if folded.isalnum():
                characters.append(folded)
                positions.append(index)
    return "".join(characters), positions


def locate_quote(quote: str, text: str) -> tuple[int, int] | None:
    """Where ``quote`` stands in ``text``, ignoring spacing, hyphenation, punctuation and case."""
    needle, _ = _squash(quote)
    haystack, positions = _squash(text)
    if len(needle) < _MIN_QUOTE_CHARS or (at := haystack.find(needle)) < 0:
        return None
    start, end = positions[at], positions[at + len(needle) - 1] + 1
    while end < len(text) and text[end] in ".%)]!?\"'\u201d\u2019":
        end += 1
    while start > 0 and text[start - 1] in "([\"'\u201c\u2018-\u2212+.":
        start -= 1
    return start, end


def parse_number(text: str) -> float | None:
    match = _NUMBER.search(normalise_for_match(text).replace("\u00b7", "."))
    return float(match[0].replace(",", "")) if match else None


def worth_reading(chunk: Chunk) -> bool:
    """Journals print their extended figures and tables below sections such as 'Additional information'."""
    if chunk.kind is not ChunkKind.TEXT:
        return True
    return not is_reference_list(chunk) and not any(_SKIPPED_SECTIONS.match(part) for part in chunk.section_path)


def _windows(chunks: Sequence[Chunk], limit: int) -> list[list[Chunk]]:
    windows: list[list[Chunk]] = []
    size = 0
    for chunk in chunks:
        # A table stays with its caption and its other parts, because its header may be there.
        same_table = bool(windows) and windows[-1][-1].spans[0].element_id == chunk.spans[0].element_id
        if not windows or (size + chunk.token_count > limit and not (same_table and size < 2 * limit)):
            windows.append([])
            size = 0
        windows[-1].append(chunk)
        size += chunk.token_count
    return windows


def _render(chunks: Sequence[Chunk]) -> str:
    blocks = []
    for number, chunk in enumerate(chunks, start=1):
        where = " > ".join([*chunk.section_path, *([chunk.label] if chunk.label else [])])
        blocks.append(f"[{number}] {where}".rstrip() + f"\n{chunk.text}")
    body = "\n\n".join(blocks)
    tag = fence_tag("passages", body)
    return f"{UNTRUSTED_NOTICE.format(tag=tag)}\n<{tag}>\n{body}\n</{tag}>"


@dataclass
class _Entry:
    entity_id: str
    type: EntityType
    name: str
    printed: set[str] = field(default_factory=set)
    introduced_by: EvidenceRecord | None = None


class _Names:
    """The named things of one paper, and every spelling the paper uses for them."""

    def __init__(self, paper_text: str) -> None:
        self._text = paper_text
        self._by_key: dict[tuple[EntityType, str], _Entry] = {}

    def _add(self, type_: EntityType, name: str) -> _Entry:
        preferred = preferred_name(type_, name)
        entry = self._by_key.get((type_, name_key(type_, name))) or self._by_key.get(
            (type_, name_key(type_, preferred))
        )
        if entry is None:
            entry = _Entry(entity_id(type_, preferred), type_, preferred)
        for spelling in (name, preferred):
            self._by_key.setdefault((type_, name_key(type_, spelling)), entry)
        entry.printed.add(name)
        return entry

    def declare(self, found: FoundEntity, evidence: EvidenceRecord | None) -> bool:
        type_ = EntityType(found.type)
        if is_generic(found.name) or not is_mentioned([found.name], self._text):
            return False
        entry = self._add(type_, found.name)
        for alias in found.aliases:
            key = (type_, name_key(type_, alias))
            other = preferred_name(type_, alias)
            contradicts = name_key(type_, other) != name_key(type_, alias) and other != entry.name
            if is_generic(alias) or key in self._by_key or contradicts or not is_mentioned([alias], self._text):
                continue
            self._by_key[key] = entry
            entry.printed.add(alias)
        if found.introduced_here and evidence and is_mentioned(entry.printed, evidence.quote):
            entry.introduced_by = entry.introduced_by or evidence
        return True

    def find(self, type_: EntityType, name: str) -> _Entry | None:
        """None when the name is not specific enough to be a node."""
        name = name.strip()
        if _SELF_REFERENCE.match(name):
            own = {e.entity_id: e for e in self._by_key.values() if e.type is type_ and e.introduced_by}
            return next(iter(own.values())) if len(own) == 1 else None
        return None if not name or is_generic(name) else self._add(type_, name)

    def summary(self) -> str:
        entries = {entry.entity_id: entry for entry in self._by_key.values()}
        lines = []
        for entry in entries.values():
            spellings = ", ".join(sorted(entry.printed))
            lines.append(
                f"- {entry.type.value}: {spellings}{' (introduced by this paper)' * bool(entry.introduced_by)}"
            )
        return "\n".join(lines) or "(none)"


@dataclass
class ExtractionReport:
    """What did not become an edge, and why. Read after each ``extract`` call through ``reports``."""

    dropped: Counter[str] = field(default_factory=Counter)
    failures: list[str] = field(default_factory=list)


class LLMGraphExtractor:
    def __init__(
        self,
        model: ChatModel,
        titles: Mapping[str, str],
        on_usage: Callable[[LLMUsage], None] | None = None,
        max_parallel: int = 4,
    ) -> None:
        self._model = model
        self._titles = titles
        self._on_usage = on_usage or (lambda _: None)
        self._slots = asyncio.Semaphore(max_parallel)
        self._entities_prompt = load_prompt("entities", PROMPT_SET)
        self._relations_prompt = load_prompt("relations", PROMPT_SET)
        self.version = f"{model.name}/{PROMPT_SET}/{short_hash(self._entities_prompt.sha, self._relations_prompt.sha)}"
        self.reports: dict[str, ExtractionReport] = {}

    async def extract(
        self, paper_id: str, chunks: Sequence[Chunk]
    ) -> tuple[list[GraphEntity], list[GraphEdge], list[EvidenceRecord]]:
        """Candidates from one paper. The same edge may appear more than once, each time with its own evidence."""
        report = self.reports[paper_id] = ExtractionReport()
        title = self._titles.get(paper_id, paper_id)
        chunks = [chunk for chunk in sorted(chunks, key=lambda c: c.order) if worth_reading(chunk)]
        names = await self._read_opening(title, chunks, report)
        windows = _windows(chunks, _WINDOW_TOKENS)
        known = names.summary()
        replies = await asyncio.gather(*(self._read(title, window, known, report) for window in windows))
        collector = _Collector(paper_entity(paper_id, title), names, self.version, report, chunks)
        for window, facts in (pair for reply in replies for pair in reply):
            collector.add(window, facts)
        return collector.result()

    async def _ask[T: BaseModel](self, prompt: Prompt, user: str, output: type[T]) -> T:
        request = ChatRequest(AgentRole.SYSTEM, f"{PROMPT_SET}/{prompt.name}", prompt.sha, prompt.text, user)
        async with self._slots:
            try:
                answer, usage = await self._model.structured(request, output)
            except LLMError as error:
                for spent in error.usage:
                    self._on_usage(spent)
                raise
        self._on_usage(usage)
        return answer

    async def _read_opening(self, title: str, chunks: Sequence[Chunk], report: ExtractionReport) -> _Names:
        names = _Names("\n".join(chunk.text for chunk in chunks))
        opening = next(iter(_windows([c for c in chunks if c.kind is ChunkKind.TEXT], _OPENING_TOKENS)), [])
        if not opening:
            return names
        try:
            found = await self._ask(self._entities_prompt, f"Title: {title}\n\n{_render(opening)}", PaperEntities)
        except LLMError as error:
            if error.code in FATAL_CODES:
                raise
            report.failures.append(f"entities: {error.code}")
            return names
        for entity in found.entities:
            chunk = _pick(opening, entity.passage, entity.quote)
            span = locate_quote(entity.quote, chunk.text) if chunk else None
            evidence = EvidenceRecord.from_chunk(chunk, *span) if chunk and span else None
            if not names.declare(entity, evidence):
                report.dropped["name_not_usable"] += 1
        return names

    async def _read(
        self, title: str, window: list[Chunk], known: str, report: ExtractionReport
    ) -> list[tuple[list[Chunk], PassageFacts]]:
        user = f"Title: {title}\n\nKnown names in this paper:\n{known}\n\n{_render(window)}"
        try:
            return [(window, await self._ask(self._relations_prompt, user, PassageFacts))]
        except LLMError as error:
            if error.code in FATAL_CODES:
                raise
            if error.code == "truncated" and len(window) > 1:
                middle = len(window) // 2
                halves = await asyncio.gather(
                    self._read(title, window[:middle], known, report), self._read(title, window[middle:], known, report)
                )
                return [pair for half in halves for pair in half]
            report.failures.append(f"{window[0].chunk_id} to {window[-1].chunk_id}: {error.code}")
            return []


def _pick(window: Sequence[Chunk], passage: int, quote: str) -> Chunk | None:
    """The numbered passage, or the one that really holds the quotation when the number is wrong."""
    numbered = window[passage - 1] if 1 <= passage <= len(window) else None
    if numbered and locate_quote(quote, numbered.text):
        return numbered
    return next((chunk for chunk in window if locate_quote(quote, chunk.text)), numbered)


class _Collector:
    def __init__(
        self, paper: GraphEntity, names: _Names, extractor: str, report: ExtractionReport, chunks: Sequence[Chunk]
    ) -> None:
        self._table_parts: dict[str, list[Chunk]] = {}
        for chunk in sorted(chunks, key=lambda c: (c.kind is not ChunkKind.CAPTION, c.order)):
            if chunk.kind is not ChunkKind.TEXT:
                self._table_parts.setdefault(chunk.spans[0].element_id, []).append(chunk)
        self._paper = paper
        self._paper_id = paper.paper_ids[0]
        self._names = names
        self._extractor = extractor
        self._report = report
        self._entries: dict[str, _Entry] = {}
        self._findings: dict[str, GraphEntity] = {}
        self._edges: list[GraphEdge] = []
        self._evidence: dict[str, EvidenceRecord] = {}

    def add(self, window: Sequence[Chunk], facts: PassageFacts) -> None:
        for relation in facts.relations:
            self._relation(window, relation)
        for finding in facts.findings:
            self._finding(window, finding)

    def result(self) -> tuple[list[GraphEntity], list[GraphEdge], list[EvidenceRecord]]:
        named = [
            GraphEntity(
                entity_id=entry.entity_id,
                type=entry.type,
                name=entry.name,
                aliases=sorted(entry.printed - {entry.name}),
                paper_ids=[self._paper_id],
            )
            for entry in self._entries.values()
        ]
        unique = {(edge.edge_id, tuple(edge.evidence_ids)): edge for edge in self._edges}
        return [self._paper, *named, *self._findings.values()], list(unique.values()), list(self._evidence.values())

    def _relation(self, window: Sequence[Chunk], found: FoundRelation) -> None:
        type_ = RelationType(found.relation)
        target = self._names.find(_TARGET_TYPE[type_], found.target)
        from_paper = type_ in _PAPER_AS_SOURCE and found.source.strip().casefold() in ("paper", "this paper")
        source = None if from_paper else self._names.find(EntityType.MODEL, found.source)
        if target is None or (source is None and not from_paper):
            self._report.dropped["name_too_general"] += 1
            return
        if source is target:
            self._report.dropped["joins_itself"] += 1
            return
        result, conditions = None, []
        if type_ is RelationType.REPORTS_METRIC:
            value = parse_number(found.value or "")
            if value is None:
                self._report.dropped["no_number"] += 1
                return
            dataset = self._names.find(EntityType.DATASET, found.dataset) if found.dataset else None
            task = self._names.find(EntityType.TASK, found.task) if found.task else None
            conditions = [entry for entry in (dataset, task) if entry]
            raw = self._as_printed(window, found)
            result = MetricResult(
                value=value,
                raw_text=raw,
                unit="%" if "%" in raw else None,
                dataset_id=dataset.entity_id if dataset else None,
                task_id=task.entity_id if task else None,
                split=found.split,
            )
        involved = [entry for entry in (source, target, *conditions) if entry]
        self._edge(
            type_,
            source.entity_id if source else self._paper.entity_id,
            target.entity_id,
            self._quote(window, found.passage, found.quote, involved),
            result,
            involved,
        )

    @staticmethod
    def _as_printed(window: Sequence[Chunk], found: FoundRelation) -> str:
        """The value as the passage spells it, for example with its interval, or just the number."""
        raw = " ".join((found.value or "").split())
        chunk = _pick(window, found.passage, found.quote)
        if chunk and normalise_for_match(raw) in normalise_for_match(chunk.text):
            return raw
        number = _NUMBER.search(normalise_for_match(raw).replace("\u00b7", "."))
        return number[0] if number else raw

    def _finding(self, window: Sequence[Chunk], found: FoundFinding) -> None:
        statement = " ".join(found.statement.split())
        quoted = self._quote(window, found.passage, found.quote, [])
        if not statement or quoted is None:
            self._report.dropped["empty_finding"] += 1
            return
        finding_id = f"finding:{self._paper_id.lower()}-{short_hash(statement)}"
        self._findings[finding_id] = GraphEntity(
            entity_id=finding_id, type=EntityType.FINDING, name=statement, paper_ids=[self._paper_id]
        )
        self._edge(RelationType.STATES_FINDING, self._paper.entity_id, finding_id, quoted, None, [])
        for thing in found.about:
            if entry := self._names.find(EntityType(thing.type), thing.name):
                evidence = self._quote(window, found.passage, found.quote, [entry])
                self._edge(RelationType.ABOUT, finding_id, entry.entity_id, evidence, None, [entry])

    def _quote(
        self, window: Sequence[Chunk], passage: int, quote: str, involved: Iterable[_Entry]
    ) -> tuple[list[EvidenceRecord], str | None] | None:
        """Evidence for one fact, and what is wrong with the model's quotation."""
        chunk = _pick(window, passage, quote)
        if chunk is None:
            return None
        span = locate_quote(quote, chunk.text)
        whole = EvidenceRecord.from_chunk(chunk)
        if span is None:
            return [whole], "quote_not_found"
        if chunk.kind is ChunkKind.TEXT and is_from_reference(chunk.text, *span):
            return [whole], "quote_from_reference_list"
        # A table row means nothing without its header, so the whole table is the evidence.
        first = whole if chunk.kind is ChunkKind.TABLE_TEXT else EvidenceRecord.from_chunk(chunk, *span)
        others = [part for part in self._table_parts.get(chunk.spans[0].element_id, []) if part is not chunk]
        support = []
        if chunk.kind is ChunkKind.TABLE_TEXT:
            support = [EvidenceRecord.from_chunk(part) for part in others if part.kind is ChunkKind.CAPTION][:1]
        for entry in involved:
            if any(is_mentioned(entry.printed, record.quote) for record in (first, *support)):
                continue
            if is_mentioned(entry.printed, whole.quote):
                first = whole
            elif part := next((p for p in others if is_mentioned(entry.printed, p.text)), None):
                support.append(EvidenceRecord.from_chunk(part))
            elif entry.introduced_by:
                support.append(entry.introduced_by)
        return [first, *support], None

    def _edge(
        self,
        type_: RelationType,
        source_id: str,
        target_id: str,
        quoted: tuple[list[EvidenceRecord], str | None] | None,
        result: MetricResult | None,
        involved: Iterable[_Entry],
    ) -> None:
        if quoted is None:
            self._report.dropped["no_such_passage"] += 1
            return
        records, problem = quoted
        for entry in involved:
            self._entries[entry.entity_id] = entry
        self._evidence |= {record.evidence_id: record for record in records}
        self._edges.append(
            GraphEdge(
                edge_id=GraphEdge.make_id(type_, source_id, target_id, self._paper_id, result),
                type=type_,
                source_id=source_id,
                target_id=target_id,
                paper_id=self._paper_id,
                evidence_ids=list(dict.fromkeys(record.evidence_id for record in records)),
                result=result,
                method=ExtractionMethod.LLM,
                extractor=self._extractor,
                status=EdgeStatus.REJECTED if problem else EdgeStatus.CANDIDATE,
                check_note=problem,
            )
        )
