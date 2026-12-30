"""Does image search help to find a figure? ``uv run python -m mari.multimodal.compare_search``

Queries are sentences in which the authors refer to one figure or table, with the reference removed; the target is that
figure or table. This needs no annotation and uses no benchmark question. It favours caption search, because authors
repeat the words of their captions, so read it as a comparison of settings and not as the platform's accuracy.
"""

from __future__ import annotations

import json
import random
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean
from typing import Annotated

import typer
from qdrant_client import QdrantClient

from ..config import get_settings
from ..contracts.documents import VISUAL_KINDS, DocumentElement, ElementKind
from ..contracts.retrieval import VisualSearchRequest
from ..db.repository import Repository
from ..interfaces import VisualRetriever
from ..runtime import run
from ..storage import PaperFiles
from .embedder import SiglipEmbedder
from .retriever import CAPTION_WEIGHT, IMAGE_WEIGHT, QdrantVisualRetriever
from .sentences import REFERENCE, references, split_sentences

app = typer.Typer(add_completion=False)
_LEAD = re.compile(
    r"\b(?:as\s+)?(?:shown|illustrated|depicted|presented|summari[sz]ed|reported|listed|see)\s+in\s*", re.I
)
_DEPTH = 20


@dataclass(frozen=True)
class Query:
    text: str
    target: str
    kind: str


def citing_queries(elements: Sequence[DocumentElement]) -> list[Query]:
    """At most one query for each figure or table of one paper: the first usable sentence about it."""
    by_label: dict[str, list[DocumentElement]] = {}
    for element in elements:
        if element.kind in VISUAL_KINDS and element.label:
            by_label.setdefault(element.label, []).append(element)
    found: dict[str, Query] = {}
    for element in elements:
        if element.kind is not ElementKind.PARAGRAPH:
            continue
        for sentence in split_sentences(element.text):
            labels = references(sentence)
            targets = by_label.get(next(iter(labels)), []) if len(labels) == 1 else []
            if len(targets) != 1 or targets[0].element_id in found:
                continue
            text = REFERENCE.sub(" ", _LEAD.sub(" ", sentence))
            text = " ".join(re.sub(r"\(\s*[a-zA-Z]?\s*\)", " ", text).split()).strip(" ,.;")
            if len(text.split()) >= 8:
                found[targets[0].element_id] = Query(text, targets[0].element_id, targets[0].kind.value)
    return list(found.values())


async def reciprocal_ranks(retriever: VisualRetriever, queries: Sequence[Query]) -> list[float]:
    """1 / rank of the target, or 0 when it is not in the first 20."""
    scores = []
    for query in queries:
        hits = await retriever.search(VisualSearchRequest(query=query.text[:2000], top_k=_DEPTH))
        scores.append(next((1 / hit.rank for hit in hits if hit.element.element_id == query.target), 0.0))
    return scores


def summarise(scores: Sequence[float]) -> dict[str, float]:
    return {
        "mrr@20": round(fmean(scores), 4),
        "recall@5": round(fmean(score >= 1 / 5 for score in scores), 4),
        "recall@10": round(fmean(score >= 1 / 10 for score in scores), 4),
    }


@app.command()
def compare(
    limit: Annotated[int, typer.Option(help="Number of queries, drawn at random. 0 uses all of them.")] = 0,
    out: Annotated[Path | None, typer.Option(help="Where to save the result as JSON.")] = None,
) -> None:
    """Compare captions alone, images alone and both, on the index that is in use."""
    settings = get_settings()
    out = out or settings.data_dir / "checks" / "visual-search.json"
    repository = Repository.from_url(settings.database_url)
    queries = [query for paper in repository.paper_ids() for query in citing_queries(repository.elements(paper))]
    if not queries:
        raise typer.BadParameter("no sentence that refers to a figure or table was found; ingest the papers first")
    if limit and limit < len(queries):
        queries = random.Random(0).sample(queries, limit)

    client = QdrantClient(url=settings.qdrant_url, timeout=60)
    embedder = SiglipEmbedder.from_settings(settings)
    files = PaperFiles(settings.papers_dir)
    weights = {"captions": (0.0, 1.0), "images": (1.0, 0.0), "both": (IMAGE_WEIGHT, CAPTION_WEIGHT)}
    report: dict[str, object] = {"queries": len(queries)}
    for name, (image, caption) in weights.items():
        retriever = QdrantVisualRetriever(client, embedder, files, image_weight=image, caption_weight=caption)
        scores = run(reciprocal_ranks(retriever, queries))
        by_kind = {
            kind: summarise([s for s, q in zip(scores, queries, strict=True) if q.kind == kind])
            for kind in sorted({q.kind for q in queries})
        }
        report[name] = {"index_version": retriever.index_version, "all": summarise(scores), **by_kind}
        typer.echo(f"{name:9} {report[name]}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    typer.echo(f"{len(queries)} queries. Saved to {out}")


if __name__ == "__main__":
    app()
