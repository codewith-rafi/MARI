"""Command line: ``mari --help``."""

from __future__ import annotations

import asyncio
import http.client
import json
import logging
import socket
import time
import urllib.error
import urllib.request
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Annotated

import typer

from .config import Settings, get_settings
from .contracts.corpus import CorpusPaper
from .db.repository import Repository
from .problems import run_command

app = typer.Typer(no_args_is_help=True, add_completion=False, help="Multimodal Agentic Research Intelligence Platform")
corpus_app = typer.Typer(no_args_is_help=True, help="Download the papers and turn them into searchable, citable data.")
app.add_typer(corpus_app, name="corpus")
models_app = typer.Typer(no_args_is_help=True, help="The three models that run on this computer.")
app.add_typer(models_app, name="models")
index_app = typer.Typer(no_args_is_help=True, help="Build the search indexes and the knowledge graph.")
app.add_typer(index_app, name="index")

Papers = Annotated[list[str] | None, typer.Argument(help="Paper ids such as PMC12166004. Default: the whole corpus.")]


def _repository(settings: Settings) -> Repository:
    repository = Repository.from_url(settings.database_url)
    repository.create_schema()
    return repository


def _read_url(url: str, attempts: int = 3) -> bytes:
    """Read a file, and try again when the connection breaks."""
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(url, timeout=120) as response:
                return response.read()
        except urllib.error.HTTPError:  # the server answered, so asking again does not help
            raise
        except (OSError, http.client.HTTPException):
            if attempt == attempts:
                raise
            time.sleep(attempt)
    raise AssertionError


def _in_use(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(1)
        return probe.connect_ex(("127.0.0.1" if host in ("0.0.0.0", "localhost") else host, port)) == 0


def _selected(settings: Settings, paper_ids: list[str] | None) -> list[CorpusPaper]:
    from .ingestion.pipeline import load_manifest

    path = settings.corpus_dir / "manifest.json"
    if not path.is_file():
        raise typer.BadParameter(f"{path} is missing. Copy the corpus manifest there first.")
    known = load_manifest(path).by_id()
    if not paper_ids:
        return list(known.values())
    if unknown := [p for p in paper_ids if p not in known]:
        raise typer.BadParameter(f"not in the corpus: {', '.join(unknown)}")
    return [known[p] for p in paper_ids]


@corpus_app.command()
def download(paper_ids: Papers = None) -> None:
    """Download PDFs and XML from the public PMC bucket and check every checksum."""
    from .ingestion.pipeline import file_sha256

    settings = get_settings()

    def fetch(paper: CorpusPaper) -> list[str]:
        problems = []
        for kind, url, expected in (
            ("pdf", paper.pdf_url, paper.pdf_sha256),
            ("xml", paper.xml_url, paper.xml_sha256),
        ):
            target = settings.corpus_dir / kind / f"{paper.paper_id}.{kind}"
            if url is None or (target.is_file() and file_sha256(target) == expected):
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_suffix(".partial")
            try:
                partial.write_bytes(_read_url(url))
            except (OSError, http.client.HTTPException) as error:
                problems.append(f"{target.name}: {error or type(error).__name__}. Run the command again.")
                continue
            if expected and file_sha256(partial) != expected:
                partial.unlink()
                problems.append(f"{target.name}: the file on the server is not the one in the frozen corpus")
                continue
            partial.replace(target)
        return problems

    papers = _selected(settings, paper_ids)
    with ThreadPoolExecutor(6) as pool:
        problems = [problem for result in pool.map(fetch, papers) for problem in result]
    typer.echo(f"{len(papers)} papers checked, {len(problems)} problems")
    for problem in problems:
        typer.echo(f"  {problem}", err=True)
    if problems:
        raise typer.Exit(1)


@corpus_app.command()
def ingest(
    paper_ids: Papers = None,
    reparse: Annotated[bool, typer.Option(help="Run MinerU again even when its result is stored.")] = False,
    overlays: Annotated[bool, typer.Option(help="Also save page images with the parsed blocks drawn on them.")] = False,
    semantic: Annotated[
        bool, typer.Option(help="Cut passages where the subject changes. Needs the text embedding model.")
    ] = False,
) -> None:
    """Parse papers and store their text, tables, figures and chunks. Can be stopped and run again."""
    from .ingestion.pipeline import Ingestor, describe

    settings = get_settings()
    similarity = None
    if semantic:
        from .retrieval.factory import make_text_embedder

        similarity = make_text_embedder(settings).neighbour_similarity
    ingestor = Ingestor(
        settings, _repository(settings), similarity=similarity, similarity_name=settings.text_embedding_model
    )
    failed = []
    for paper in _selected(settings, paper_ids):
        try:
            document, chunks = ingestor.ingest(paper, settings.corpus_dir / "pdf" / f"{paper.paper_id}.pdf", reparse)
            if overlays:
                ingestor.draw_overlays(document)
        except (OSError, ValueError, RuntimeError) as error:
            failed.append(paper.paper_id)
            typer.echo(f"{paper.paper_id}: failed. {error}", err=True)
            continue
        typer.echo(describe(document, chunks))
    if failed:
        typer.echo(f"{len(failed)} papers failed: {', '.join(failed)}", err=True)
        raise typer.Exit(1)


@corpus_app.command()
def quality(
    paper_ids: Papers = None,
    output: Annotated[Path | None, typer.Option(help="Write the per-paper numbers to this JSON file.")] = None,
) -> None:
    """Compare the parsed papers with the publishers' own XML."""
    from .contracts.documents import Chunk, ParsedDocument
    from .ingestion.jats import compare_with_xml
    from .storage import PaperFiles

    settings = get_settings()
    files = PaperFiles(settings.papers_dir)
    results = []
    for paper in _selected(settings, paper_ids):
        path, xml = files.document(paper.paper_id), settings.corpus_dir / "xml" / f"{paper.paper_id}.xml"
        if not path.is_file() or not xml.is_file():
            continue
        document = ParsedDocument.model_validate_json(path.read_text(encoding="utf-8"))
        lines = files.chunks(paper.paper_id).read_text(encoding="utf-8").splitlines()
        results.append(compare_with_xml(document, [Chunk.model_validate_json(line) for line in lines], xml))
    if not results:
        typer.echo("Nothing to compare: ingest some papers first.", err=True)
        raise typer.Exit(1)
    typer.echo(f"{len(results)} papers")
    for name, found, expected in (
        ("figures found", "figures_found", "figures_expected"),
        ("tables found", "tables_found", "tables_expected"),
        ("captions correct", "captions_correct", "captions_checked"),
        ("paragraphs found", "paragraphs_found", "paragraphs_expected"),
    ):
        got, total = (sum(getattr(r, field) for r in results) for field in (found, expected))
        typer.echo(f"  {name:<17} {got:>5} of {total:<5} {got / total if total else 0:.1%}")
    if output:
        output.write_text(json.dumps([r.model_dump() for r in results], indent=1), encoding="utf-8", newline="\n")


@models_app.command("download")
def download_models() -> None:
    """Download the models to data/models, from the source that MARI_MODEL_SOURCE names. About 6 GB."""
    from .model_files import download as fetch
    from .model_files import is_downloaded, model_names

    settings = get_settings()
    for name in model_names(settings):
        if is_downloaded(name, settings):
            typer.echo(f"{name}: already here")
            continue
        typer.echo(f"{name}: downloading from {settings.model_source}")
        try:
            typer.echo(f"  saved in {fetch(name, settings)}")
        except Exception as error:  # the download libraries raise many kinds of errors
            typer.echo(f"  failed: {str(error).splitlines()[0] if str(error) else type(error).__name__}", err=True)
            typer.echo("  Run this again to continue. If the site is blocked, set another MARI_MODEL_SOURCE.", err=True)
            raise typer.Exit(1) from None


@models_app.command("check")
def check_models() -> None:
    """Load each model, test it on a small task with a known answer, and measure the speed."""
    from .multimodal.embedder import SiglipEmbedder
    from .multimodal.model_check import colours_matched
    from .retrieval.check import check
    from .retrieval.models import BgeM3Embedder, BgeReranker
    from .runtime import run

    settings = get_settings()

    async def work() -> bool:
        ok = await check(
            BgeM3Embedder(settings.text_embedding_model, settings.model_device),
            BgeReranker(settings.reranker_model, settings.model_device),
        )
        typer.echo(f"\nLoading {settings.visual_embedding_model} ...")
        right = await colours_matched(SiglipEmbedder.from_settings(settings))
        typer.echo(f"  {'ok' if right == 3 else 'FAILED'}: matched {right} of 3 pictures to their description")
        return ok and right == 3

    try:
        ok = run(work())
    except (OSError, ValueError, RuntimeError) as error:
        typer.echo(f"\nA model could not be used: {str(error).splitlines()[0]}", err=True)
        raise typer.Exit(1) from None
    typer.echo("\nAll three models work." if ok else "\nSomething is wrong. Keep this output to ask for help.")
    raise typer.Exit(0 if ok else 1)


def _add_index_commands() -> None:
    from .graph.build import build as build_graph
    from .multimodal.build import build as build_figures
    from .retrieval.build import build as build_passages

    index_app.command("passages")(build_passages)
    index_app.command("figures")(build_figures)
    index_app.command("graph")(build_graph)


_add_index_commands()


@app.command()
def check(
    api: Annotated[bool, typer.Option(help="Also ask the language model one tiny question.")] = True,
) -> None:
    """Show what is ready on this computer and how to fix the rest."""
    from .checkup import findings
    from .runtime import run

    results = run(findings(get_settings(), api))
    for item in results:
        state = "ok     " if item.ok else "slow   " if item.name == "Graphics card" else "MISSING"
        typer.echo(f"{state}  {item.name}: {item.detail}")
        if item.fix:
            typer.echo(f"         fix: {item.fix}")
    raise typer.Exit(0 if all(item.ok or item.name == "Graphics card" for item in results) else 1)


@app.command()
def tools() -> None:
    """Start only the MCP tool server. The experiments need it, ``mari start`` brings its own."""
    from .runtime import run
    from .services import serve_tools

    settings = get_settings()
    run(serve_tools(settings, _repository(settings)))


@app.command()
def start(host: str = "127.0.0.1", port: int = 8000, browser: bool = True) -> None:
    """Start everything: the tool server, the agents, the HTTP API and the web interface. Stop it with Ctrl+C."""
    import uvicorn

    from .runtime import run
    from .services import tool_server_process, web_app

    settings = get_settings()
    is_local = host in ("127.0.0.1", "localhost") or settings.published_locally
    if not is_local and not settings.api_token.get_secret_value():
        raise typer.BadParameter("set MARI_API_TOKEN before making the API reachable from other computers")
    address = f"http://127.0.0.1:{port}"
    if _in_use(host, port):
        typer.echo(f"Port {port} is in use. MARI may already be running: open {address}.", err=True)
        typer.echo("Otherwise choose another port, for example: uv run mari start --port 8010", err=True)
        raise typer.Exit(1)
    repository = _repository(settings)

    async def work() -> None:
        async with web_app(settings, repository) as application:
            # A page that follows a run keeps its connection open, so stopping must not wait for it.
            config = uvicorn.Config(application, host=host, port=port, log_level="warning", timeout_graceful_shutdown=2)
            server = uvicorn.Server(config)
            # Cutting such a connection at the end is not an error worth a traceback.
            logging.getLogger("uvicorn.error").addFilter(lambda _: not server.should_exit)
            typer.echo(f"MARI is starting at {address} (stop it with Ctrl+C)")
            if browser:
                asyncio.get_running_loop().call_later(2, webbrowser.open, address)
            await server.serve()

    typer.echo("Loading the search models. This can take a minute.")
    try:
        with tool_server_process(settings):
            run(work())
    except KeyboardInterrupt:
        pass
    except RuntimeError as error:
        typer.echo(f"MARI could not start: {error}", err=True)
        raise typer.Exit(1) from None


def main() -> None:
    run_command(app)


if __name__ == "__main__":
    main()
