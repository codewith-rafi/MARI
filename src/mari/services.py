"""Starts the running parts: the MCP tool server, and the web server with the agents and the interface."""

from __future__ import annotations

import logging
import subprocess
import sys
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from urllib.parse import urlsplit

import httpx

from .config import Settings
from .contracts.api import GraphView
from .contracts.mcp_tools import ResolveEntityOutput
from .db.repository import Repository
from .model_files import is_downloaded
from .storage import PaperFiles

log = logging.getLogger(__name__)


async def serve_tools(settings: Settings, repository: Repository) -> None:
    """The MCP server. A part whose index has not been built yet makes only its own tools fail."""
    from .graph.factory import make_graph_store
    from .mcp_server.server import Backends, create_server, serve
    from .multimodal import QdrantVisualRetriever, SiglipEmbedder
    from .retrieval.factory import make_passage_retriever, make_text_embedder
    from .retrieval.models import BgeReranker

    graph = make_graph_store(settings, repository)
    pictures = SiglipEmbedder.from_settings(settings)
    embedder = make_text_embedder(settings)
    reranker = BgeReranker(settings.reranker_model, settings.model_device)
    backends = Backends(
        repository,
        PaperFiles(settings.papers_dir),
        make_passage_retriever(settings, embedder, reranker=reranker),
        QdrantVisualRetriever.from_settings(settings, repository, pictures),
        graph,
    )
    try:
        # Loading a model takes longer than a tool call may take, so it happens before the first call.
        for name, model in ((settings.text_embedding_model, embedder), (settings.visual_embedding_model, pictures)):
            if is_downloaded(name, settings):
                await model.embed_query("warm-up")
            else:
                log.warning("%s is not downloaded. Run: uv run mari models download", name)
        if is_downloaded(settings.reranker_model, settings):
            await reranker.score("warm-up", ["warm-up"])
        await serve(create_server(backends), settings.mcp_url)
    finally:
        await graph.close()


@asynccontextmanager
async def web_app(settings: Settings, repository: Repository) -> AsyncIterator[object]:
    """The FastAPI application with everything it needs. Use it on the loop of ``mari.runtime.run``."""
    import neo4j

    from .agents.service import open_run_service
    from .api.app import create_app
    from .evaluation.wiring import make_prices, read_overview
    from .graph.factory import make_graph_store
    from .graph.store import read_neighbourhood
    from .multimodal import VlmInterpreter
    from .providers.llm import OpenAICompatibleModel

    prices = make_prices(settings)
    reader = VlmInterpreter.from_settings(settings, repository, OpenAICompatibleModel(settings.vlm, prices))
    store = make_graph_store(settings, repository)
    driver = neo4j.GraphDatabase.driver(
        settings.neo4j_url,
        auth=(settings.neo4j_user, settings.neo4j_password.get_secret_value()),
        notifications_min_severity="OFF",
    )

    def neighbourhood(entity_id: str, hops: int) -> GraphView:
        try:
            return read_neighbourhood(driver, entity_id, hops)
        except (neo4j.exceptions.DriverError, neo4j.exceptions.Neo4jError) as error:
            raise ConnectionError("Neo4j cannot be reached, or refused the password in .env.") from error

    async def find(name: str) -> ResolveEntityOutput:
        return ResolveEntityOutput(matches=await store.resolve(name, None, 10))

    try:
        async with open_run_service(settings, repository, OpenAICompatibleModel(settings.llm, prices), reader) as runs:
            yield create_app(
                settings,
                repository,
                runs=runs,
                graph=neighbourhood,
                graph_search=find,
                experiments=lambda: read_overview(settings),
            )
    finally:
        await store.close()
        driver.close()


def _answers(url: str) -> bool:
    """Whether a web server is listening there. Any reply counts, also an error."""
    parts = urlsplit(url)
    try:
        httpx.get(f"{parts.scheme}://{parts.netloc}/", timeout=2, trust_env=False)
    except httpx.HTTPError:
        return False
    return True


@contextmanager
def tool_server_process(settings: Settings, wait_s: float = 300) -> Iterator[None]:
    """Run ``mari tools`` beside this program and stop it at the end. An already running one is used as it is."""
    if _answers(settings.mcp_url):
        yield
        return
    process = subprocess.Popen([sys.executable, "-m", "mari.cli", "tools"])
    try:
        deadline = time.monotonic() + wait_s
        while not _answers(settings.mcp_url):
            if process.poll() is not None:
                raise RuntimeError("the MCP tool server stopped while starting. Its message is above.")
            if time.monotonic() > deadline:
                raise RuntimeError(f"the MCP tool server did not answer within {wait_s:.0f} seconds")
            time.sleep(0.3)
        yield
    finally:
        process.terminate()
        try:
            process.wait(10)
        except subprocess.TimeoutExpired:
            process.kill()
