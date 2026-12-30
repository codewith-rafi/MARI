"""Runs whose state is kept in PostgreSQL. Needs the database from docker compose, or MARI_TEST_DATABASE_URL."""

from __future__ import annotations

import asyncio
import os

import pytest
from fakes import FakeReader, Script, make_backends

from mari.agents.service import LangGraphRunService, open_checkpointer
from mari.agents.system import AgentSystem, manifest_builder
from mari.config import PROJECT_ROOT, Settings, get_settings
from mari.contracts.agents import HumanReview
from mari.contracts.api import CreateRunRequest
from mari.contracts.experiment import load_experiments
from mari.mcp_server.server import create_server

pytestmark = pytest.mark.services


async def test_a_waiting_run_survives_a_restart_in_postgresql(tmp_path, monkeypatch):
    """Two services with their own connections: the second one knows only what is in the database."""
    monkeypatch.setenv("LANGGRAPH_STRICT_MSGPACK", "true")
    url = os.environ.get("MARI_TEST_DATABASE_URL") or get_settings().database_url
    assert url.startswith("postgresql"), "set MARI_TEST_DATABASE_URL"
    backends = make_backends(tmp_path)
    settings = Settings(_env_file=None, data_dir=tmp_path)
    configs = load_experiments(PROJECT_ROOT / "configs" / "experiments")

    def service(saver) -> LangGraphRunService:
        system = AgentSystem(llm=Script(), tools=create_server(backends), visuals=FakeReader(), checkpointer=saver)
        manifest = manifest_builder(settings, backends.repository)
        return LangGraphRunService(backends.repository, system, configs, manifest)

    async def wait_for(runs, run_id, status):
        async with asyncio.timeout(30):
            async for event in runs.events(run_id):
                if event.type == "status" and event.status == status:
                    return

    question = "Which F1 score did AlphaCXR reach on CheXpert?"
    async with open_checkpointer(url) as saver:
        first = service(saver)
        run = await first.create(CreateRunRequest(question=question, require_review=True))
        await wait_for(first, run.run_id, "awaiting_review")
        await first.close()

    async with open_checkpointer(url) as saver:
        second = service(saver)
        await second.recover()
        await second.review(run.run_id, HumanReview(action="approve"))
        await wait_for(second, run.run_id, "completed")
        assert (await second.get(run.run_id)).report.status == "answered"
        async with asyncio.timeout(10):  # the checkpoints go just after the final status is announced
            while await saver.aget_tuple({"configurable": {"thread_id": run.run_id}}) is not None:
                await asyncio.sleep(0.05)
