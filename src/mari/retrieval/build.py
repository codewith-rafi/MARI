"""Build the passage index from the ingested papers: ``uv run python -m mari.retrieval.build``."""

from __future__ import annotations

import logging
from typing import Annotated

import typer
from qdrant_client import AsyncQdrantClient

from ..config import get_settings
from ..db.repository import Repository
from ..runtime import run
from .factory import make_text_embedder, paper_info
from .index import QdrantPassageRetriever

app = typer.Typer(add_completion=False)


@app.command()
def build(
    drop_old: Annotated[bool, typer.Option(help="Delete earlier versions of the index afterwards.")] = False,
) -> None:
    """Embed every passage and switch search to the new index. Safe to stop and start again."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    settings = get_settings()
    repository = Repository.from_url(settings.database_url)
    chunks = repository.chunks()
    if not chunks:
        raise typer.BadParameter("no papers have been ingested yet")
    papers = paper_info(repository)

    async def work() -> None:
        retriever = QdrantPassageRetriever(
            AsyncQdrantClient(url=settings.qdrant_url, timeout=60), make_text_embedder(settings), papers=papers
        )
        await retriever.index(chunks)
        typer.echo(f"{len(chunks)} passages from {len(papers)} papers. Index version: {retriever.index_version}")
        if drop_old:
            typer.echo(f"Deleted {len(await retriever.drop_old_versions())} earlier versions.")

    run(work())


if __name__ == "__main__":
    app()
