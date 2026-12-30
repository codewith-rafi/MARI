"""Build the knowledge graph: ``uv run python -m mari.graph.build``.

Each paper is extracted and checked on its own and saved to ``data/graph/papers/<paper_id>.json``. Running the command
again reads those files and only pays for papers that are new, changed or failed. The files are then joined, stored in
PostgreSQL (all edges) and Neo4j (verified edges).
"""

from __future__ import annotations

import asyncio
import logging
import os
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated

import typer

from ..config import get_settings
from ..contracts.base import Contract, PaperId, short_hash
from ..contracts.corpus import CorpusManifest
from ..contracts.documents import Chunk
from ..contracts.evidence import EvidenceRecord
from ..contracts.graph import EdgeStatus, GraphEdge, GraphEntity
from ..contracts.trace import LLMUsage
from ..db.repository import Repository
from ..providers.llm import ChatModel, LLMError, OpenAICompatibleModel
from ..providers.pricing import PriceTable
from ..runtime import run
from .consolidate import consolidate
from .extract import FATAL_CODES, LLMGraphExtractor, worth_reading
from .factory import make_graph_store
from .metadata import metadata_graph
from .store import Neo4jGraphStore
from .verify import EdgeVerifier

log = logging.getLogger(__name__)
app = typer.Typer(add_completion=False)


class PaperGraph(Contract):
    """The checked graph of one paper, with what it cost."""

    paper_id: PaperId
    recipe: str
    entities: list[GraphEntity]
    edges: list[GraphEdge]
    evidence: list[EvidenceRecord]
    dropped: dict[str, int] = {}
    failures: list[str] = []
    usage: list[LLMUsage] = []

    @property
    def cost_usd(self) -> float | None:
        costs = [u.cost_usd for u in self.usage]
        return None if None in costs else sum(c for c in costs if c is not None)


def _save(path: Path, graph: PaperGraph) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".part")
    partial.write_text(graph.model_dump_json(), encoding="utf-8")
    os.replace(partial, path)


def _load(path: Path, recipe: str) -> PaperGraph | None:
    """The saved result, unless the text, the prompts or the model changed, or something failed last time."""
    if not path.exists():
        return None
    graph = PaperGraph.model_validate_json(path.read_text(encoding="utf-8"))
    return graph if graph.recipe == recipe and not graph.failures else None


async def build_paper(
    paper_id: str, title: str, chunks: Sequence[Chunk], repository: Repository, model: ChatModel, directory: Path
) -> PaperGraph:
    """Extract and check one paper, or read the saved result."""
    usage: list[LLMUsage] = []
    extractor = LLMGraphExtractor(model, {paper_id: title}, usage.append)
    verifier = EdgeVerifier(model, repository.element, usage.append)
    recipe = short_hash(extractor.version, verifier.version, title, [c.model_dump(mode="json") for c in chunks])
    path = directory / f"{paper_id}.json"
    if saved := await asyncio.to_thread(_load, path, recipe):
        return saved
    entities, edges, evidence = await extractor.extract(paper_id, chunks)
    report = extractor.reports[paper_id]
    try:
        edges = await verifier.verify(entities, edges, evidence)
    except LLMError as error:
        if error.code in FATAL_CODES:
            raise
        report.failures.append(f"verify: {error.code}")
    graph = PaperGraph(
        paper_id=paper_id,
        recipe=recipe,
        entities=entities,
        edges=edges,
        evidence=evidence,
        dropped=dict(report.dropped),
        failures=report.failures,
        usage=usage,
    )
    await asyncio.to_thread(_save, path, graph)
    return graph


def graph_version(entities: Sequence[GraphEntity], edges: Sequence[GraphEdge]) -> str:
    return f"gr-{short_hash([e.model_dump(mode='json') for e in (*entities, *edges)])}"


async def store_graph(
    graphs: Sequence[PaperGraph], manifest: CorpusManifest, repository: Repository, store: Neo4jGraphStore
) -> tuple[list[GraphEntity], list[GraphEdge]]:
    """Join the papers and write every store. Returns the entities in the graph and all edges, rejected ones too."""
    wanted = {graph.paper_id for graph in graphs}
    base_entities, base_edges = metadata_graph(
        [paper for paper in manifest.papers if paper.paper_id in wanted], manifest.corpus_version
    )
    entities, edges = consolidate(
        [*base_entities, *(e for g in graphs for e in g.entities)], [*base_edges, *(e for g in graphs for e in g.edges)]
    )
    verified = [edge for edge in edges if edge.status is EdgeStatus.VERIFIED]
    connected = {i for edge in verified for i in (edge.source_id, edge.target_id)}
    connected |= {
        i for edge in verified if edge.result for i in (edge.result.dataset_id, edge.result.task_id) if i is not None
    }
    entities = [entity for entity in entities if entity.entity_id in connected or entity.entity_id.startswith("paper:")]
    # Evidence goes first, so that the graph never cites a passage that is not stored yet.
    await asyncio.to_thread(repository.save_evidence, [r for g in graphs for r in g.evidence])
    await asyncio.to_thread(repository.replace_edges, edges)
    await store.replace(entities, verified, graph_version(entities, verified))
    return entities, edges


def summary(graphs: Sequence[PaperGraph], entities: Sequence[GraphEntity], edges: Sequence[GraphEdge]) -> str:
    extracted = [edge for edge in edges if edge.method == "llm"]
    verified = Counter(edge.type.value for edge in edges if edge.status is EdgeStatus.VERIFIED)
    reasons = Counter((edge.check_note or "").split(":")[0] for edge in extracted if edge.status is EdgeStatus.REJECTED)
    dropped = sum((Counter(g.dropped) for g in graphs), Counter())
    costs = [g.cost_usd for g in graphs]
    accepted = sum(edge.status is EdgeStatus.VERIFIED for edge in extracted)
    lines = [
        f"Entities: {dict(Counter(e.type.value for e in entities))}",
        f"Verified edges: {dict(verified)}",
        f"Extracted edges accepted: {accepted} of {len(extracted)}",
        f"Rejected because: {dict(reasons)}",
        f"Dropped before checking: {dict(dropped)}",
        f"Model cost: {'unknown price' if None in costs else f'{sum(c for c in costs if c is not None):.2f} USD'}",
    ]
    if failed := [g for g in graphs if g.failures]:
        lines.append(f"Incomplete papers, run the command again for them: {', '.join(g.paper_id for g in failed)}")
    return "\n".join(lines)


@app.command()
def build(
    limit: Annotated[int | None, typer.Option(help="Only the first N papers, to try it out cheaply.")] = None,
    dry_run: Annotated[bool, typer.Option(help="Show how much text would be read, then stop.")] = False,
    parallel: Annotated[int, typer.Option(min=1, max=16, help="Papers worked on at the same time.")] = 4,
) -> None:
    """Extract, check and store the knowledge graph. Safe to stop and start again."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    settings = get_settings()
    repository = Repository.from_url(settings.database_url)
    manifest = CorpusManifest.model_validate_json((settings.corpus_dir / "manifest.json").read_text(encoding="utf-8"))
    papers = {i: paper for i in repository.paper_ids()[:limit] if (paper := repository.paper(i))}
    if not papers:
        raise typer.BadParameter("no papers have been ingested yet")
    if dry_run:
        tokens = [c.token_count for i in papers for c in repository.chunks(i) if worth_reading(c)]
        typer.echo(
            f"{len(papers)} papers with {sum(tokens):,} tokens of text. Each token is read about three times: "
            "for names, for relationships and for checking."
        )
        return
    model = OpenAICompatibleModel(settings.llm, PriceTable.load(settings.config_dir / "pricing.yaml"))

    async def work() -> None:
        store = make_graph_store(settings, repository)
        try:
            await store.check()  # before any money is spent
            await build_and_store(store)
        finally:
            await store.close()

    async def build_and_store(store: Neo4jGraphStore) -> None:
        slots = asyncio.Semaphore(parallel)
        directory = settings.data_dir / "graph" / "papers"

        async def one(paper_id: str) -> PaperGraph:
            async with slots:
                chunks = await asyncio.to_thread(repository.chunks, paper_id)
                graph = await build_paper(paper_id, papers[paper_id].title, chunks, repository, model, directory)
                accepted = sum(edge.status is EdgeStatus.VERIFIED for edge in graph.edges)
                log.info("%s: %d of %d edges verified", paper_id, accepted, len(graph.edges))
                return graph

        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(one(paper_id)) for paper_id in papers]
        graphs = [task.result() for task in tasks]
        entities, edges = await store_graph(graphs, manifest, repository, store)
        typer.echo(summary(graphs, entities, edges))
        typer.echo(f"Graph version: {store.graph_version}")

    try:
        run(work())
    except (ExceptionGroup, ConnectionError) as error:
        first = error
        while isinstance(first, ExceptionGroup):
            first = first.exceptions[0]
        if not isinstance(first, LLMError | ConnectionError):
            raise
        typer.echo(f"Stopped: {first} Finished papers are saved; run the command again to continue.", err=True)
        raise typer.Exit(1) from None


if __name__ == "__main__":
    app()
