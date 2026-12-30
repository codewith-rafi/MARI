"""Relational schema. Contracts are stored whole as JSON; columns exist only for what is filtered or joined on."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import JSON, DateTime, ForeignKey, Index, String, Text, UniqueConstraint
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

Json = JSON().with_variant(JSONB(), "postgresql")


class Base(DeclarativeBase):
    type_annotation_map = {dict[str, Any]: Json, datetime: DateTime(timezone=True), str: Text}


class PaperRow(Base):
    __tablename__ = "papers"

    paper_id: Mapped[str] = mapped_column(String(40), primary_key=True)
    title: Mapped[str]
    year: Mapped[int | None]
    pdf_sha256: Mapped[str] = mapped_column(String(64))
    metadata_json: Mapped[dict[str, Any]]
    parse_json: Mapped[dict[str, Any]]  # ParsedDocument without its elements
    ingested_at: Mapped[datetime]


class ElementRow(Base):
    __tablename__ = "elements"
    __table_args__ = (Index("ix_elements_paper_page", "paper_id", "page"),)

    element_id: Mapped[str] = mapped_column(String(80), primary_key=True)
    paper_id: Mapped[str] = mapped_column(ForeignKey("papers.paper_id", ondelete="CASCADE"))
    kind: Mapped[str] = mapped_column(String(20), index=True)
    page: Mapped[int]
    position: Mapped[int]
    payload: Mapped[dict[str, Any]]


class ChunkRow(Base):
    __tablename__ = "chunks"
    __table_args__ = (UniqueConstraint("paper_id", "position"),)

    chunk_id: Mapped[str] = mapped_column(String(60), primary_key=True)
    paper_id: Mapped[str] = mapped_column(ForeignKey("papers.paper_id", ondelete="CASCADE"))
    position: Mapped[int]
    payload: Mapped[dict[str, Any]]


class EvidenceRow(Base):
    __tablename__ = "evidence"

    evidence_id: Mapped[str] = mapped_column(String(20), primary_key=True)
    paper_id: Mapped[str] = mapped_column(String(40), index=True)
    element_id: Mapped[str] = mapped_column(String(80))
    payload: Mapped[dict[str, Any]]


class GraphEdgeRow(Base):
    """Every extracted edge, including rejected ones. Neo4j holds only the verified edges."""

    __tablename__ = "graph_edges"

    edge_id: Mapped[str] = mapped_column(String(20), primary_key=True)
    type: Mapped[str] = mapped_column(String(30), index=True)
    paper_id: Mapped[str] = mapped_column(String(40), index=True)
    status: Mapped[str] = mapped_column(String(20), index=True)
    payload: Mapped[dict[str, Any]]


class RunRow(Base):
    __tablename__ = "runs"

    run_id: Mapped[str] = mapped_column(String(40), primary_key=True)
    experiment_id: Mapped[str] = mapped_column(String(20), index=True)
    status: Mapped[str] = mapped_column(String(20), index=True)
    created_at: Mapped[datetime] = mapped_column(index=True)
    payload: Mapped[dict[str, Any]]  # RunDetail


class RunEventRow(Base):
    __tablename__ = "run_events"

    run_id: Mapped[str] = mapped_column(ForeignKey("runs.run_id", ondelete="CASCADE"), primary_key=True)
    seq: Mapped[int] = mapped_column(primary_key=True)
    payload: Mapped[dict[str, Any]]


class QuestionResultRow(Base):
    __tablename__ = "question_results"

    question_id: Mapped[str] = mapped_column(String(40), primary_key=True)
    experiment_id: Mapped[str] = mapped_column(String(20), primary_key=True)
    config_hash: Mapped[str] = mapped_column(String(20), primary_key=True)
    payload: Mapped[dict[str, Any]]
