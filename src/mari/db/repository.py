"""All reads and writes of the relational store. Synchronous: call it through ``asyncio.to_thread`` in async code."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from sqlalchemy import Engine, create_engine, delete, event, func, make_url, select
from sqlalchemy.orm import Session

from ..contracts.api import RunDetail, RunEvent, RunList, RunSummary
from ..contracts.base import Contract, utc_now
from ..contracts.benchmark import QuestionResult
from ..contracts.corpus import CorpusPaper
from ..contracts.documents import Chunk, DocumentElement, ElementKind, PageInfo, ParsedDocument
from ..contracts.evidence import EvidenceRecord
from ..contracts.graph import EdgeStatus, GraphEdge
from ..contracts.mcp_tools import PaperSummary
from .models import (
    Base,
    ChunkRow,
    ElementRow,
    EvidenceRow,
    GraphEdgeRow,
    PaperRow,
    QuestionResultRow,
    RunEventRow,
    RunRow,
)

_SUMMARY_FIELDS = set(RunSummary.model_fields)


def _dump(contract: Contract) -> dict[str, Any]:
    return contract.model_dump(mode="json")


def make_engine(url: str) -> Engine:
    parsed = make_url(url)
    if parsed.get_backend_name() != "sqlite":
        return create_engine(parsed, pool_pre_ping=True)
    if parsed.database and parsed.database != ":memory:":
        Path(parsed.database).parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(parsed)

    @event.listens_for(engine, "connect")
    def _enable_foreign_keys(connection: Any, _: Any) -> None:
        connection.execute("PRAGMA foreign_keys=ON")

    return engine


class Repository:
    def __init__(self, engine: Engine) -> None:
        self._engine = engine

    @classmethod
    def from_url(cls, url: str) -> Repository:
        return cls(make_engine(url))

    def create_schema(self) -> None:
        Base.metadata.create_all(self._engine)

    def ping(self) -> None:
        with Session(self._engine) as session:
            session.execute(select(1))

    # --- Papers ---

    def save_paper(self, paper: CorpusPaper, document: ParsedDocument, chunks: Sequence[Chunk]) -> None:
        """Replace everything stored about one paper, in one transaction."""
        parse = document.model_dump(mode="json", exclude={"elements"})
        with Session(self._engine) as session, session.begin():
            session.execute(delete(PaperRow).where(PaperRow.paper_id == paper.paper_id))
            session.add(
                PaperRow(
                    paper_id=paper.paper_id,
                    title=paper.title,
                    year=paper.year,
                    pdf_sha256=document.pdf_sha256,
                    metadata_json=_dump(paper),
                    parse_json=parse,
                    ingested_at=utc_now(),
                )
            )
            session.flush()
            session.add_all(
                ElementRow(
                    element_id=e.element_id,
                    paper_id=e.paper_id,
                    kind=e.kind.value,
                    page=e.region.page,
                    position=e.order,
                    payload=_dump(e),
                )
                for e in document.elements
            )
            session.add_all(
                ChunkRow(chunk_id=c.chunk_id, paper_id=c.paper_id, position=c.order, payload=_dump(c)) for c in chunks
            )

    def paper(self, paper_id: str) -> CorpusPaper | None:
        with Session(self._engine) as session:
            row = session.get(PaperRow, paper_id)
            return CorpusPaper.model_validate(row.metadata_json) if row else None

    def paper_ids(self) -> list[str]:
        with Session(self._engine) as session:
            return list(session.scalars(select(PaperRow.paper_id).order_by(PaperRow.paper_id)))

    def chunking(self) -> str | None:
        """The rule that cut the text into passages, as ``parser.options["chunking"]`` of the papers says."""
        with Session(self._engine) as session:
            stored = session.scalars(select(PaperRow.parse_json)).all()
        rules = {(parse.get("parser", {}).get("options") or {}).get("chunking") for parse in stored} - {None}
        return " and ".join(sorted(map(str, rules))) or None

    def paper_summaries(
        self,
        query: str = "",
        year_from: int | None = None,
        year_to: int | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> tuple[list[PaperSummary], int]:
        """Every word of ``query`` must occur in the title, authors, journal or topic tags."""
        statement = select(PaperRow).order_by(PaperRow.year.desc(), PaperRow.paper_id)
        if year_from is not None:
            statement = statement.where(PaperRow.year >= year_from)
        if year_to is not None:
            statement = statement.where(PaperRow.year <= year_to)
        words = query.casefold().split()
        with Session(self._engine) as session:
            rows = []
            for row in session.scalars(statement):
                meta = row.metadata_json
                tags = [*(meta.get("modalities_auto") or []), *(meta.get("tasks_auto") or [])]
                haystack = " ".join([row.title, *meta.get("authors", []), meta.get("journal") or "", *tags]).casefold()
                if all(word in haystack for word in words):
                    rows.append(row)
            page = rows[offset : offset + limit]
            counts = {
                (paper_id, kind): count
                for paper_id, kind, count in session.execute(
                    select(ElementRow.paper_id, ElementRow.kind, func.count())
                    .where(ElementRow.paper_id.in_([row.paper_id for row in page]))
                    .where(ElementRow.kind.in_(["figure", "table"]))
                    .group_by(ElementRow.paper_id, ElementRow.kind)
                )
            }
            return [self._summary(row, counts) for row in page], len(rows)

    @staticmethod
    def _summary(row: PaperRow, counts: dict[tuple[str, str], int]) -> PaperSummary:
        meta = row.metadata_json
        return PaperSummary(
            paper_id=row.paper_id,
            title=row.title,
            authors=meta.get("authors", []),
            year=row.year,
            journal=meta.get("journal"),
            doi=meta.get("doi"),
            license=meta["license"],
            pages=len(row.parse_json["pages"]),
            figures=counts.get((row.paper_id, "figure"), 0),
            tables=counts.get((row.paper_id, "table"), 0),
        )

    def pages(self, paper_id: str) -> list[PageInfo]:
        with Session(self._engine) as session:
            row = session.get(PaperRow, paper_id)
            return [PageInfo.model_validate(page) for page in row.parse_json["pages"]] if row else []

    def elements(
        self, paper_id: str, page: int | None = None, kinds: Iterable[ElementKind] | None = None
    ) -> list[DocumentElement]:
        statement = select(ElementRow.payload).where(ElementRow.paper_id == paper_id).order_by(ElementRow.position)
        if page is not None:
            statement = statement.where(ElementRow.page == page)
        if kinds is not None:
            statement = statement.where(ElementRow.kind.in_([kind.value for kind in kinds]))
        with Session(self._engine) as session:
            return [DocumentElement.model_validate(payload) for payload in session.scalars(statement)]

    def element(self, element_id: str) -> DocumentElement | None:
        with Session(self._engine) as session:
            row = session.get(ElementRow, element_id)
            return DocumentElement.model_validate(row.payload) if row else None

    def chunks(self, paper_id: str | None = None) -> list[Chunk]:
        statement = select(ChunkRow.payload).order_by(ChunkRow.paper_id, ChunkRow.position)
        if paper_id is not None:
            statement = statement.where(ChunkRow.paper_id == paper_id)
        with Session(self._engine) as session:
            return [Chunk.model_validate(payload) for payload in session.scalars(statement)]

    def chunk_window(self, chunk_id: str, neighbours: int = 0) -> list[Chunk]:
        with Session(self._engine) as session:
            row = session.get(ChunkRow, chunk_id)
            if row is None:
                return []
            statement = (
                select(ChunkRow.payload)
                .where(ChunkRow.paper_id == row.paper_id)
                .where(ChunkRow.position.between(row.position - neighbours, row.position + neighbours))
                .order_by(ChunkRow.position)
            )
            return [Chunk.model_validate(payload) for payload in session.scalars(statement)]

    # --- Evidence and graph audit trail ---

    def save_evidence(self, records: Iterable[EvidenceRecord]) -> None:
        with Session(self._engine) as session, session.begin():
            for r in records:
                session.merge(
                    EvidenceRow(
                        evidence_id=r.evidence_id,
                        paper_id=r.paper_id,
                        element_id=r.locator.element_id,
                        payload=_dump(r),
                    )
                )

    def evidence(self, evidence_ids: Sequence[str]) -> dict[str, EvidenceRecord]:
        statement = select(EvidenceRow).where(EvidenceRow.evidence_id.in_(evidence_ids))
        with Session(self._engine) as session:
            return {r.evidence_id: EvidenceRecord.model_validate(r.payload) for r in session.scalars(statement)}

    def save_edges(self, edges: Iterable[GraphEdge]) -> None:
        with Session(self._engine) as session, session.begin():
            for e in edges:
                session.merge(
                    GraphEdgeRow(
                        edge_id=e.edge_id,
                        type=e.type.value,
                        paper_id=e.paper_id,
                        status=e.status.value,
                        payload=_dump(e),
                    )
                )

    def replace_edges(self, edges: Iterable[GraphEdge]) -> None:
        """Make these the only stored edges, in one transaction. Used when the whole graph is built again."""
        with Session(self._engine) as session, session.begin():
            session.execute(delete(GraphEdgeRow))
            session.add_all(
                GraphEdgeRow(
                    edge_id=e.edge_id, type=e.type.value, paper_id=e.paper_id, status=e.status.value, payload=_dump(e)
                )
                for e in edges
            )

    def edges(self, status: EdgeStatus | None = None, paper_id: str | None = None) -> list[GraphEdge]:
        statement = select(GraphEdgeRow.payload).order_by(GraphEdgeRow.edge_id)
        if status is not None:
            statement = statement.where(GraphEdgeRow.status == status.value)
        if paper_id is not None:
            statement = statement.where(GraphEdgeRow.paper_id == paper_id)
        with Session(self._engine) as session:
            return [GraphEdge.model_validate(payload) for payload in session.scalars(statement)]

    # --- Runs ---

    def save_run(self, run: RunDetail) -> None:
        with Session(self._engine) as session, session.begin():
            session.merge(
                RunRow(
                    run_id=run.run_id,
                    experiment_id=run.experiment_id,
                    status=run.status.value,
                    created_at=run.created_at,
                    payload=_dump(run),
                )
            )

    def run(self, run_id: str) -> RunDetail | None:
        with Session(self._engine) as session:
            row = session.get(RunRow, run_id)
            return RunDetail.model_validate(row.payload) if row else None

    def runs(self, limit: int = 20, offset: int = 0) -> RunList:
        statement = select(RunRow.payload).order_by(RunRow.created_at.desc()).limit(limit).offset(offset)
        with Session(self._engine) as session:
            total = session.scalar(select(func.count()).select_from(RunRow)) or 0
            summaries = [
                RunSummary.model_validate({k: v for k, v in payload.items() if k in _SUMMARY_FIELDS})
                for payload in session.scalars(statement)
            ]
        return RunList(runs=summaries, total=total)

    def append_event(self, item: RunEvent) -> None:
        with Session(self._engine) as session, session.begin():
            session.add(RunEventRow(run_id=item.run_id, seq=item.seq, payload=_dump(item)))

    def events(self, run_id: str, after_seq: int = 0) -> list[dict[str, Any]]:
        statement = (
            select(RunEventRow.payload)
            .where(RunEventRow.run_id == run_id, RunEventRow.seq > after_seq)
            .order_by(RunEventRow.seq)
        )
        with Session(self._engine) as session:
            return list(session.scalars(statement))

    # --- Experiment results ---

    def save_result(self, result: QuestionResult) -> None:
        with Session(self._engine) as session, session.begin():
            session.merge(
                QuestionResultRow(
                    question_id=result.question_id,
                    experiment_id=result.manifest.experiment_id,
                    config_hash=result.manifest.config_hash,
                    payload=_dump(result),
                )
            )

    def results(self, experiment_id: str | None = None) -> list[QuestionResult]:
        statement = select(QuestionResultRow.payload).order_by(QuestionResultRow.question_id)
        if experiment_id is not None:
            statement = statement.where(QuestionResultRow.experiment_id == experiment_id)
        with Session(self._engine) as session:
            return [QuestionResult.model_validate(payload) for payload in session.scalars(statement)]
