"""Against the real databases: ``docker compose up -d``, then ``uv run pytest -m services``."""

from __future__ import annotations

import uuid

import pytest
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.graph import END, START, StateGraph
from sqlalchemy import make_url, text

from mari.config import Settings
from mari.contracts.agents import ResearchState
from mari.contracts.evidence import EvidenceRecord
from mari.db.models import Base
from mari.db.repository import Repository, make_engine
from mari.runtime import checkpoint_serializer

pytestmark = pytest.mark.services


@pytest.fixture
def database_url():
    """A temporary schema, so the test never touches ingested papers."""
    url = make_url(Settings().database_url)
    if url.get_backend_name() != "postgresql":
        pytest.skip("MARI_DATABASE_URL does not point to PostgreSQL")
    schema = f"test_{uuid.uuid4().hex[:12]}"
    engine = make_engine(url.render_as_string(hide_password=False))
    with engine.begin() as connection:
        connection.execute(text(f"CREATE SCHEMA {schema}"))
    scoped = url.update_query_dict({"options": f"-csearch_path={schema}"})
    yield scoped.render_as_string(hide_password=False)
    with engine.begin() as connection:
        connection.execute(text(f"DROP SCHEMA {schema} CASCADE"))


def test_a_paper_round_trips_through_postgres(database_url, paper, document, chunk):
    repository = Repository.from_url(database_url)
    repository.create_schema()
    repository.save_paper(paper, document, [chunk])
    repository.save_paper(paper, document, [chunk])
    record = EvidenceRecord.from_chunk(chunk)
    repository.save_evidence([record, record])
    assert repository.chunks() == [chunk]
    assert repository.elements("PMC1") == document.elements
    assert repository.evidence([record.evidence_id]) == {record.evidence_id: record}
    assert repository.paper_summaries("x-ray")[0][0].figures == 1
    assert len(Base.metadata.tables) == 8


async def test_a_run_can_resume_from_postgres(database_url, chunk):
    record = EvidenceRecord.from_chunk(chunk)

    async def collect(state):
        return {"evidence": {record.evidence_id: record}}

    graph = StateGraph(ResearchState)
    graph.add_node("collect", collect)
    graph.add_edge(START, "collect")
    graph.add_edge("collect", END)
    thread = {"configurable": {"thread_id": uuid.uuid4().hex}}
    connection = database_url.replace("postgresql+psycopg", "postgresql")
    async with AsyncPostgresSaver.from_conn_string(connection, serde=checkpoint_serializer()) as saver:
        await saver.setup()
        await graph.compile(checkpointer=saver).ainvoke({"question": "q"}, thread)
    async with AsyncPostgresSaver.from_conn_string(connection, serde=checkpoint_serializer()) as saver:
        state = await graph.compile(checkpointer=saver).aget_state(thread)
    assert state.values["evidence"] == {record.evidence_id: record}
