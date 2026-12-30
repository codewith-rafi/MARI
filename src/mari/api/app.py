"""FastAPI application. It serves stored data itself and hands every question to a ``RunService``."""

import asyncio
import secrets
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Annotated, Any
from urllib.parse import urlsplit

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import RootModel
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.responses import Response
from starlette.staticfiles import StaticFiles
from starlette.types import Scope

from .. import __version__
from ..config import Settings
from ..contracts.api import (
    ApiError,
    CreateRunRequest,
    ExperimentOverview,
    ExperimentSummary,
    GraphView,
    HealthResponse,
    PageContent,
    PaperDetail,
    PaperList,
    ReviewRequest,
    RunDetail,
    RunEvent,
    RunList,
    ServiceHealth,
)
from ..contracts.base import ElementId, EvidenceId, PaperId
from ..contracts.documents import VISUAL_KINDS
from ..contracts.evidence import EvidenceRecord
from ..contracts.experiment import load_experiments
from ..contracts.mcp_tools import ResolveEntityOutput
from ..db.repository import Repository
from ..interfaces import ReviewConflict, RunService
from ..storage import PaperFiles

GraphReader = Callable[[str, int], GraphView]
GraphSearch = Callable[[str], Awaitable[ResolveEntityOutput]]
#: Returns None while there is no finished experiment to show.
ExperimentReader = Callable[[], ExperimentOverview | None]


class _Interface(StaticFiles):
    """The built React application. Its own page addresses, such as /runs/1, all load index.html."""

    async def get_response(self, path: str, scope: Scope) -> Response:
        try:
            response = await super().get_response(path, scope)
        except StarletteHTTPException as error:
            is_page = error.status_code == 404 and "." not in path.replace("\\", "/").rsplit("/", 1)[-1]
            if not is_page or path.replace("\\", "/").startswith("api/"):
                raise
            response = await super().get_response("index.html", scope)
        # Windows may name another type for these in its registry, and browsers then refuse to run them.
        if path.endswith((".js", ".mjs")):
            response.headers["content-type"] = "text/javascript; charset=utf-8"
        return response


class RunEventMessage(RootModel[RunEvent]):
    """The JSON in the ``data:`` line of each server-sent event."""


def _error(status: int, code: str, message: str) -> HTTPException:
    return HTTPException(status, detail=ApiError(code=code, message=message).model_dump())


def create_app(
    settings: Settings,
    repository: Repository,
    runs: RunService | None = None,
    graph: GraphReader | None = None,
    graph_search: GraphSearch | None = None,
    experiments: ExperimentReader | None = None,
) -> FastAPI:
    """``runs``, ``graph`` and ``experiments`` are optional so that the API works before those parts are installed."""
    files = PaperFiles(settings.papers_dir)
    configs = load_experiments(settings.config_dir / "experiments")

    def authorise(authorization: Annotated[str | None, Header()] = None) -> None:
        expected = settings.api_token.get_secret_value()
        if expected and not secrets.compare_digest((authorization or "").encode(), f"Bearer {expected}".encode()):
            raise _error(401, "unauthorized", "Send the access token as 'Authorization: Bearer <token>'.")

    app = FastAPI(
        title="Multimodal Agentic Research Intelligence Platform",
        version=__version__,
        dependencies=[Depends(authorise)],
        responses={code: {"model": ApiError} for code in (401, 404, 409, 503)},
    )
    app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=["*"], allow_headers=["*"])
    if not settings.api_token.get_secret_value():
        # Without a token, a web page must not reach the API through a domain name that it points at this computer.
        app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"], www_redirect=False)

    @app.exception_handler(HTTPException)
    async def _http_error(_: Request, error: HTTPException) -> JSONResponse:
        body: Any = error.detail
        if not isinstance(body, dict):
            body = {"code": "error", "message": str(error.detail)}
        return JSONResponse(body, status_code=error.status_code, headers=error.headers)

    def run_service() -> RunService:
        if runs is None:
            raise _error(503, "agents_unavailable", "The agent system is not running.")
        return runs

    Runs = Annotated[RunService, Depends(run_service)]

    # --- Runs ---

    @app.post("/api/runs", status_code=202, tags=["runs"])
    async def create_run(body: CreateRunRequest, service: Runs) -> RunDetail:
        if body.experiment_id not in configs:
            raise _error(404, "unknown_experiment", f"There is no experiment '{body.experiment_id}'.")
        known = set(await asyncio.to_thread(repository.paper_ids))
        if unknown := sorted(set(body.paper_ids or []) - known):
            raise _error(404, "unknown_paper", f"Not in the corpus: {', '.join(unknown)}.")
        return await service.create(body)

    @app.get("/api/runs", tags=["runs"])
    async def list_runs(
        service: Runs, limit: Annotated[int, Query(ge=1, le=100)] = 20, offset: Annotated[int, Query(ge=0)] = 0
    ) -> RunList:
        return await service.list(limit, offset)

    async def _existing(run_id: str, service: RunService) -> RunDetail:
        run = await service.get(run_id)
        if run is None:
            raise _error(404, "unknown_run", f"There is no run '{run_id}'.")
        return run

    @app.get("/api/runs/{run_id}", tags=["runs"])
    async def get_run(run_id: str, service: Runs) -> RunDetail:
        return await _existing(run_id, service)

    @app.post("/api/runs/{run_id}/review", tags=["runs"])
    async def review_run(run_id: str, body: ReviewRequest, service: Runs) -> RunDetail:
        run = await _existing(run_id, service)
        if run.status != "awaiting_review":
            raise _error(409, "not_awaiting_review", f"This run is {run.status.value.replace('_', ' ')}.")
        try:
            return await service.review(run_id, body)
        except ReviewConflict as conflict:
            raise _error(409, conflict.code, str(conflict)) from conflict

    @app.post("/api/runs/{run_id}/cancel", tags=["runs"])
    async def cancel_run(run_id: str, service: Runs) -> RunDetail:
        run = await _existing(run_id, service)
        if run.status.finished:
            raise _error(409, "already_finished", f"This run is {run.status.value}.")
        return await service.cancel(run_id)

    @app.get(
        "/api/runs/{run_id}/events",
        tags=["runs"],
        response_class=StreamingResponse,
        responses={200: {"model": RunEventMessage, "description": "text/event-stream; one RunEvent per message."}},
    )
    async def run_events(
        run_id: str, service: Runs, last_event_id: Annotated[int, Header(ge=0)] = 0
    ) -> StreamingResponse:
        await _existing(run_id, service)

        async def stream() -> AsyncIterator[str]:
            async for item in service.events(run_id, last_event_id):
                yield f"id: {item.seq}\nevent: {item.type}\ndata: {item.model_dump_json()}\n\n"

        return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

    # --- Papers ---

    @app.get("/api/papers", tags=["papers"])
    def list_papers(
        query: str = "",
        year_from: int | None = None,
        year_to: int | None = None,
        limit: Annotated[int, Query(ge=1, le=200)] = 50,
        offset: Annotated[int, Query(ge=0)] = 0,
    ) -> PaperList:
        papers, total = repository.paper_summaries(query, year_from, year_to, limit, offset)
        return PaperList(papers=papers, total=total)

    @app.get("/api/papers/{paper_id}", tags=["papers"])
    def get_paper(paper_id: PaperId) -> PaperDetail:
        paper = repository.paper(paper_id)
        if paper is None:
            raise _error(404, "unknown_paper", f"There is no paper '{paper_id}'.")
        pages = repository.pages(paper_id)
        visuals = repository.elements(paper_id, kinds=VISUAL_KINDS)
        return PaperDetail(
            paper_id=paper_id,
            title=paper.title,
            authors=paper.authors,
            year=paper.year,
            journal=paper.journal,
            doi=paper.doi,
            license=paper.license,
            pages=len(pages),
            figures=sum(v.kind == "figure" for v in visuals),
            tables=sum(v.kind == "table" for v in visuals),
            landing_page=paper.landing_page,
            derivatives_allowed=paper.derivatives_allowed,
            page_info=pages,
            visuals=visuals,
        )

    @app.get("/api/papers/{paper_id}/pdf", tags=["papers"], response_class=FileResponse)
    def get_pdf(paper_id: PaperId) -> FileResponse:
        path = files.pdf(paper_id)
        if not path.is_file():
            raise _error(404, "unknown_paper", f"There is no PDF for '{paper_id}'.")
        return FileResponse(path, media_type="application/pdf", content_disposition_type="inline")

    @app.get("/api/papers/{paper_id}/pages/{page}", tags=["papers"])
    def get_page(paper_id: PaperId, page: int) -> PageContent:
        info = next((p for p in repository.pages(paper_id) if p.page == page), None)
        if info is None:
            raise _error(404, "unknown_page", f"'{paper_id}' has no page {page}.")
        return PageContent(paper_id=paper_id, page=info, elements=repository.elements(paper_id, page))

    @app.get("/api/elements/{element_id}/image", tags=["papers"], response_class=FileResponse)
    def get_image(element_id: ElementId) -> FileResponse:
        element = repository.element(element_id)
        path = files.image(element) if element else None
        if path is None or not path.is_file():
            raise _error(404, "no_image", f"There is no image for '{element_id}'.")
        return FileResponse(path, media_type="image/png")

    @app.get("/api/evidence/{evidence_id}", tags=["papers"])
    def get_evidence(evidence_id: EvidenceId) -> EvidenceRecord:
        record = repository.evidence([evidence_id]).get(evidence_id)
        if record is None:
            raise _error(404, "unknown_evidence", f"There is no evidence '{evidence_id}'.")
        return record

    # --- Graph and experiments ---

    @app.get("/api/graph", tags=["graph"])
    async def find_entities(query: Annotated[str, Query(min_length=1, max_length=200)]) -> ResolveEntityOutput:
        """Entities that a name could mean, best first."""
        if graph_search is None:
            raise _error(503, "graph_unavailable", "The knowledge graph is not running.")
        try:
            return await graph_search(query)
        except ConnectionError as error:
            raise _error(503, "graph_unavailable", str(error)) from error

    @app.get("/api/graph/{entity_id}", tags=["graph"])
    def get_graph(entity_id: str, hops: Annotated[int, Query(ge=1, le=3)] = 1) -> GraphView:
        if graph is None:
            raise _error(503, "graph_unavailable", "The knowledge graph is not running.")
        try:
            return graph(entity_id, hops)
        except ConnectionError as error:
            raise _error(503, "graph_unavailable", str(error)) from error

    @app.get("/api/experiments", tags=["experiments"])
    def get_experiments() -> ExperimentOverview:
        if experiments is not None and (overview := experiments()):
            return overview
        done: dict[str, int] = {}
        for result in repository.results():
            done[result.manifest.experiment_id] = done.get(result.manifest.experiment_id, 0) + 1
        return ExperimentOverview(
            experiments=[
                ExperimentSummary(
                    experiment_id=c.experiment_id,
                    name=c.name,
                    tests=c.tests,
                    compare_with=c.compare_with,
                    questions_done=done.get(c.experiment_id, 0),
                )
                for c in configs.values()
            ]
        )

    @app.get("/api/health", tags=["system"])
    async def health() -> HealthResponse:
        async def check(name: str, probe: Callable[[], Any]) -> ServiceHealth:
            try:
                result = probe()
                if asyncio.iscoroutine(result):
                    await result
            except Exception as error:
                return ServiceHealth(name=name, ok=False, detail=type(error).__name__)
            return ServiceHealth(name=name, ok=True)

        async with httpx.AsyncClient(timeout=3) as client:

            async def qdrant() -> None:
                (await client.get(f"{settings.qdrant_url}/readyz")).raise_for_status()

            async def neo4j() -> None:
                url = urlsplit(settings.neo4j_url)
                _, writer = await asyncio.wait_for(asyncio.open_connection(url.hostname, url.port or 7687), 3)
                writer.close()

            services = await asyncio.gather(
                check("database", lambda: asyncio.to_thread(repository.ping)),
                check("qdrant", qdrant),
                check("neo4j", neo4j),
            )
        services.append(ServiceHealth(name="agents", ok=runs is not None))
        return HealthResponse(ok=all(s.ok for s in services), version=__version__, services=services)

    if (settings.frontend_dir / "index.html").is_file():  # last, so that it cannot hide an API address
        app.mount("/", _Interface(directory=settings.frontend_dir, html=True), name="interface")

    return app
