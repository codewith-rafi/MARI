"""Build the figure and table index from the ingested papers: ``uv run python -m mari.multimodal.build``."""

from __future__ import annotations

import logging

import typer

from ..config import get_settings
from ..contracts.documents import VISUAL_KINDS
from ..db.repository import Repository
from ..runtime import run
from ..storage import PaperFiles
from .embedder import SiglipEmbedder
from .retriever import QdrantVisualRetriever

app = typer.Typer(add_completion=False)


@app.command()
def build() -> None:
    """Embed every figure and table and switch search to the new index. Can be stopped and started again."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    settings = get_settings()
    repository = Repository.from_url(settings.database_url)
    papers = repository.paper_ids()
    elements = [element for paper in papers for element in repository.elements(paper, kinds=VISUAL_KINDS)]
    if not elements:
        raise typer.BadParameter("no figures or tables have been ingested yet")
    files = PaperFiles(settings.papers_dir)
    missing = [e.element_id for e in elements if (path := files.image(e)) is None or not path.is_file()]
    if missing:
        typer.echo(f"{len(missing)} have no image and can only be found by their text, for example {missing[0]}.")
    retriever = QdrantVisualRetriever.from_settings(settings, repository, SiglipEmbedder.from_settings(settings))
    run(retriever.index(elements))
    typer.echo(f"{len(elements)} figures and tables from {len(papers)} papers. Version: {retriever.index_version}")


if __name__ == "__main__":
    app()
