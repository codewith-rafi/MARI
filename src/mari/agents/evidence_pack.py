"""Choosing what the writer sees: rank fusion, the evidence budget, and short handles instead of hashes."""

from __future__ import annotations

import math
import re
from collections.abc import Collection, Hashable, Iterable, Sequence
from dataclasses import dataclass, field
from itertools import chain, zip_longest

from ..contracts.agents import EvidenceFindings, MultimodalFindings
from ..contracts.base import EvidenceId
from ..contracts.documents import DocumentElement
from ..contracts.evidence import EvidenceKind, EvidenceRecord, ReadingCheck, VisualInterpretation, VisualReading
from ..contracts.graph import GraphPath
from ..prompts import UNTRUSTED_NOTICE, fence_tag, render_evidence

_CHARACTERS_PER_TOKEN = 3.5


def estimate_tokens(text: str) -> int:
    """Close enough for a limit that is the same in every condition. Real usage comes from the provider."""
    return math.ceil(len(text) / _CHARACTERS_PER_TOKEN)


def fuse[T: Hashable](rankings: Iterable[Sequence[T]], k: int = 60) -> list[T]:
    """Reciprocal rank fusion. Ties keep the order in which items were first seen."""
    scores: dict[T, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(dict.fromkeys(ranking), start=1):
            scores[item] = scores.get(item, 0.0) + 1 / (k + rank)
    return sorted(scores, key=lambda item: -scores[item])


def fence(text: str, name: str) -> str:
    """Mark other text that comes from papers, such as titles and entity names, as untrusted data."""
    tag = fence_tag(name, text)
    return f"{UNTRUSTED_NOTICE.format(tag=tag)}\n<{tag}>\n{text}\n</{tag}>"


_RANGE = re.compile(r"\b([A-Za-z])(\d+)\s*(?:-|\u2013|\u2014|\.\.+|to|through)\s*(?:\1)?(\d+)\b", re.IGNORECASE)


def _expand(match: re.Match[str]) -> str:
    """'E1-E3' names three records."""
    first, last = int(match[2]), int(match[3])
    if not first <= last <= first + 50:
        return match[0]
    return " ".join(f"{match[1]}{n}" for n in range(first, last + 1))


def with_source(paths: Iterable[GraphPath], evidence: Collection[EvidenceId]) -> list[GraphPath]:
    """Keep the relationships whose evidence is shown. A path breaks where one of its steps has none."""
    kept: dict[tuple[str, ...], GraphPath] = {}
    for path in paths:
        start = 0
        for n in range(len(path.edges) + 1):
            if n < len(path.edges) and any(e in evidence for e in path.edges[n].evidence_ids):
                continue
            if n > start:
                part = GraphPath(entities=path.entities[start : n + 1], edges=path.edges[start:n])
                kept.setdefault(tuple(edge.edge_id for edge in part.edges), part)
            start = n + 1
    return list(kept.values())


def describe_path(path: GraphPath, handles: dict[EvidenceId, str]) -> str:
    """'CheXagent -EVALUATED_ON-> MIMIC-CXR [E2]', with the reported value where there is one."""
    parts = [path.entities[0].name]
    for edge, left, right in zip(path.edges, path.entities, path.entities[1:], strict=False):
        label = edge.type.value
        if edge.result is not None:
            label += f" {edge.result.raw_text}"
            if edge.result.dataset_id:
                label += f" on {edge.result.dataset_id.split(':', 1)[1]}"
        cites = "".join(f"[{handles[e]}]" for e in edge.evidence_ids if e in handles)
        arrow = f" -{label}-> " if edge.source_id == left.entity_id else f" <-{label}- "
        parts.append(f"{arrow}{right.name} {cites}".rstrip())
    return "".join(parts)


@dataclass
class EvidencePack:
    """An ordered set of records with the handles E1, E2, ... under which a model sees them."""

    records: list[EvidenceRecord]
    paths: list[GraphPath] = field(default_factory=list)
    prefix: str = "E"
    #: Records that did not fit.
    cut: int = 0

    def __post_init__(self) -> None:
        self._by_handle = {f"{self.prefix}{n}": record for n, record in enumerate(self.records, start=1)}
        self.handles: dict[EvidenceId, str] = {r.evidence_id: h for h, r in self._by_handle.items()}

    @property
    def by_id(self) -> dict[EvidenceId, EvidenceRecord]:
        return {record.evidence_id: record for record in self.records}

    def resolve(self, handles: Iterable[str]) -> tuple[list[EvidenceId], list[str]]:
        """Turn the model's handles into evidence ids. The second list holds the ones that do not exist."""
        known: list[EvidenceId] = []
        unknown: list[str] = []
        for text in handles:
            for handle in re.findall(r"[A-Za-z]+-?\w+", _RANGE.sub(_expand, text)) or [text]:
                record = self._by_handle.get(handle.upper())
                if record is None:
                    unknown.append(handle)
                elif record.evidence_id not in known:
                    known.append(record.evidence_id)
        return known, unknown

    def render(self, only: Iterable[EvidenceId] | None = None) -> str:
        wanted = self.handles.keys() if only is None else set(only)
        text = render_evidence(r for r in self.records if r.evidence_id in wanted)
        for evidence_id, handle in self.handles.items():
            text = text.replace(f"[{evidence_id}]", f"[{handle}]")
        lines = [describe_path(p, self.handles) for p in self.paths] if only is None else []
        if lines:
            text += "\n\nRelationships found in the knowledge graph:\n" + fence("\n".join(lines), "graph")
        return text


def cost_of(record: EvidenceRecord) -> int:
    return estimate_tokens(render_evidence([record], tag="t")) - estimate_tokens(UNTRUSTED_NOTICE)


def within(records: Iterable[EvidenceRecord], max_tokens: int) -> list[EvidenceRecord]:
    """Take records in order while they fit. One that is too long is skipped, and shorter ones may still follow."""
    chosen: list[EvidenceRecord] = []
    used = 0
    for record in records:
        cost = cost_of(record)
        if used + cost <= max_tokens:
            chosen.append(record)
            used += cost
    return chosen


def visual_record(element: DocumentElement, interpretation: VisualInterpretation, max_tokens: int) -> EvidenceRecord:
    """Evidence for a figure or table. A very long table is quoted by its caption; the reading covers its cells."""
    record = EvidenceRecord.from_visual(element, interpretation)
    if cost_of(record) > max_tokens and element.caption:
        record = EvidenceRecord.from_visual(element.model_copy(update={"text": ""}), interpretation)
    return record


# When one value was read twice, a contradiction is never hidden by the other result.
_WORST_FIRST = (ReadingCheck.MISMATCHED, ReadingCheck.MATCHED, ReadingCheck.PRINTED, ReadingCheck.UNCHECKED)


def _merge_readings(records: Sequence[EvidenceRecord]) -> EvidenceRecord:
    """One figure can be read for several sub-questions. Keep every reading in one record."""
    interpretations = [r.interpretation for r in records if r.interpretation]
    if len(interpretations) < 2:
        return next((r for r in records if r.interpretation), records[0])
    first = interpretations[0]
    readings: dict[tuple[str, str, str | None], VisualReading] = {}
    for reading in chain.from_iterable(i.readings for i in interpretations):
        known = readings.setdefault((reading.name, reading.value, reading.unit), reading)
        if _WORST_FIRST.index(reading.check) < _WORST_FIRST.index(known.check):
            readings[(reading.name, reading.value, reading.unit)] = reading
    merged = first.model_copy(
        update={
            "question": " / ".join(dict.fromkeys(i.question for i in interpretations if i.question)) or None,
            "description": "\n".join(dict.fromkeys(i.description for i in interpretations)),
            "readings": list(readings.values()),
        }
    )
    return records[0].model_copy(update={"interpretation": merged})


def build_pack(
    findings: dict[str, EvidenceFindings],
    visual_findings: dict[str, MultimodalFindings],
    max_tokens: int,
) -> EvidencePack:
    """The evidence shown to the writer. The result depends only on the state, so later nodes can rebuild it.

    Sub-questions take turns, so a long one cannot push out the others. Text and visual evidence alternate.
    """
    order = sorted(set(findings) | set(visual_findings))
    queues = []
    for key in order:
        text = findings[key].evidence if key in findings else []
        visual = visual_findings[key].evidence if key in visual_findings else []
        queues.append([r for r in chain.from_iterable(zip_longest(text, visual)) if r is not None])
    ranked = [r for r in chain.from_iterable(zip_longest(*queues)) if r is not None]

    same: dict[EvidenceId, list[EvidenceRecord]] = {}
    for record in ranked:
        same.setdefault(record.evidence_id, []).append(record)
    records = [_merge_readings(group) for group in same.values()]
    # The flat text of a table or a caption repeats what the record of the table or figure itself holds. It is only
    # dropped when that record is shown.
    dropped: set[EvidenceId] = set()
    while True:
        chosen = within((r for r in records if r.evidence_id not in dropped), max_tokens)
        quoted = {r.locator.element_id: r.quote for r in chosen if r.interpretation}
        repeats = {
            r.evidence_id for r in chosen if not r.interpretation and r.quote in quoted.get(r.locator.element_id, "")
        }
        if not repeats:
            break
        dropped |= repeats
    ids = {r.evidence_id for r in chosen}
    paths = with_source((path for key in order if key in findings for path in findings[key].graph_paths), ids)
    left = max_tokens - sum(cost_of(r) for r in chosen)
    kept = []
    for path in paths:
        left -= estimate_tokens(describe_path(path, {}))
        if left < 0:
            break
        kept.append(path)
    return EvidencePack(chosen, kept, cut=len(records) - len(chosen) - len(dropped))


def is_visual(record: EvidenceRecord) -> bool:
    return record.kind in (EvidenceKind.FIGURE, EvidenceKind.TABLE)
