"""``mari check``: what is ready on this computer, and the command that makes the rest ready."""

from __future__ import annotations

import shutil
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from pydantic import BaseModel
from qdrant_client import AsyncQdrantClient

from .config import Settings
from .contracts.trace import AgentRole
from .db.repository import Repository
from .model_files import is_downloaded, model_names


@dataclass(frozen=True)
class Finding:
    name: str
    ok: bool
    detail: str
    fix: str = ""


class _Reply(BaseModel):
    answer: int


async def check_model_api(settings: Settings) -> str:
    """One very small paid call, in the JSON form that the agents use."""
    from .providers.llm import ChatRequest, OpenAICompatibleModel

    model = OpenAICompatibleModel(settings.llm)
    request = ChatRequest(
        role=AgentRole.PLANNER,
        prompt_name="check",
        prompt_sha="none",
        system="You answer in JSON.",
        user="What is 17 + 25?",
    )
    reply, usage = await model.structured(request, _Reply)
    if reply.answer != 42:
        raise ValueError(f"the model answered {reply.answer} instead of 42")
    return f"{usage.served_model} answers in the expected form"


async def findings(settings: Settings, call_api: bool) -> list[Finding]:
    from .graph.factory import make_graph_store
    from .multimodal.retriever import ALIAS
    from .retrieval.factory import make_passage_retriever

    results: list[Finding] = []

    async def look(name: str, fix: str, probe: Callable[[], Awaitable[str]]) -> None:
        try:
            results.append(Finding(name, True, await probe()))
        except Exception as error:  # every problem is a finding, and the other checks still run
            message = (str(error).strip() or type(error).__name__).splitlines()[0]
            results.append(Finding(name, False, message[:200], fix))

    def need(condition: object, message: str) -> None:
        if not condition:
            raise ValueError(message)

    async def papers() -> str:
        repository = Repository.from_url(settings.database_url)
        repository.create_schema()
        count = len(repository.paper_ids())
        need(count, "the database works, but no papers are loaded")
        return f"{count} papers"

    async def models() -> str:
        missing = [name for name in model_names(settings) if not is_downloaded(name, settings)]
        need(not missing, f"not downloaded: {', '.join(missing)}")
        return "BGE-M3, reranker and SigLIP are downloaded"

    async def device() -> str:
        import torch

        need(torch.cuda.is_available(), "no graphics card in use. Everything works, but searches are slow")
        return torch.cuda.get_device_name(0)

    async def passages() -> str:
        return f"version {await make_passage_retriever(settings).open()}"

    async def visuals() -> str:
        client = AsyncQdrantClient(url=settings.qdrant_url, timeout=10)
        names = [alias.alias_name for alias in (await client.get_aliases()).aliases]
        need(ALIAS in names, "figures and tables have not been indexed yet")
        return "ready"

    async def graph() -> str:
        store = make_graph_store(settings, Repository.from_url(settings.database_url))
        try:
            return f"version {await store.open()}"
        finally:
            await store.close()

    async def interface() -> str:
        need((settings.frontend_dir / "index.html").is_file(), "the web interface is not built")
        return "ready"

    async def key() -> str:
        need(settings.llm.api_key.get_secret_value(), "MARI_LLM__API_KEY is empty in .env")
        need(settings.vlm.api_key.get_secret_value(), "MARI_VLM__API_KEY is empty in .env")
        return await check_model_api(settings) if call_api else "set, not tried"

    async def docker() -> str:
        need(shutil.which("docker"), "Docker was not found")
        return "installed"

    await look("Docker", "Install Docker Desktop and start it", docker)
    await look("Papers in PostgreSQL", "docker compose up -d, then: uv run mari corpus ingest", papers)
    await look("Models", "uv run mari models download", models)
    await look("Graphics card", "uv run python scripts/use_gpu.py", device)
    await look("Passage index (Qdrant)", "uv run mari index passages", passages)
    await look("Figure index (Qdrant)", "uv run mari index figures", visuals)
    await look("Knowledge graph (Neo4j)", "uv run mari index graph", graph)
    await look("Language model", "Put your key in .env, or check your credit", key)
    await look("Web interface", "cd frontend, npm ci, npm run build", interface)
    return results
