"""Measuring how good the extracted edges are, by hand.

``sample`` writes a CSV with random accepted and rejected edges next to their evidence. A person fills in the column
``correct`` with yes or no, and ``score`` turns that into precision (accepted edges that are right) and the share of
rejected edges that were right after all. The language model's own verdicts are never used as the measurement.
"""

from __future__ import annotations

import csv
import math
import random
from pathlib import Path
from typing import Annotated

import typer

from ..config import get_settings
from ..contracts.evidence import EvidenceRecord
from ..contracts.graph import EdgeStatus, GraphEdge, GraphEntity
from ..db.repository import Repository
from .verify import statement

app = typer.Typer(add_completion=False)
_COLUMNS = ["edge_id", "relation", "paper_id", "page", "location", "statement", "evidence", "correct", "comment"]


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval for a proportion. It stays inside 0 to 1 and works for small samples."""
    if n == 0:
        return 0.0, 1.0
    p = successes / n
    centre, spread = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (centre - spread) / (1 + z * z / n)), min(1.0, (centre + spread) / (1 + z * z / n))


def pick(edges: list[GraphEdge], n_verified: int, n_rejected: int, seed: int) -> list[GraphEdge]:
    """Random edges, shuffled together so that the reader cannot tell which were accepted."""
    rng = random.Random(seed)
    extracted = sorted((e for e in edges if e.method == "llm" and e.type != "ABOUT"), key=lambda e: e.edge_id)
    chosen = []
    for status, n in ((EdgeStatus.VERIFIED, n_verified), (EdgeStatus.REJECTED, n_rejected)):
        group = [edge for edge in extracted if edge.status is status]
        chosen += rng.sample(group, min(n, len(group)))
    rng.shuffle(chosen)
    return chosen


def _plain(text: str) -> str:
    """Text from a paper must not run as a spreadsheet formula."""
    return f"'{text}" if text[:1] in "=+-@\t\r" else text


def row(edge: GraphEdge, entities: dict[str, GraphEntity], evidence: dict[str, EvidenceRecord]) -> dict[str, str]:
    records = [evidence[i] for i in edge.evidence_ids]
    return {
        "edge_id": edge.edge_id,
        "relation": edge.type.value,
        "paper_id": edge.paper_id,
        "page": str(records[0].locator.page),
        "location": records[0].locator.label or " > ".join(records[0].locator.section_path),
        "statement": _plain(statement(edge, entities)),
        "evidence": _plain("\n---\n".join(record.quote for record in records)),
        "correct": "",
        "comment": "",
    }


def judge(rows: list[dict[str, str]], status: dict[str, EdgeStatus]) -> dict[EdgeStatus, tuple[int, int]]:
    """For accepted and rejected edges: how many a person called correct, out of how many answered."""
    counts = {EdgeStatus.VERIFIED: [0, 0], EdgeStatus.REJECTED: [0, 0]}
    for line in rows:
        answer = line["correct"].strip().casefold()
        if answer in ("yes", "y", "1", "true"):
            correct = 1
        elif answer in ("no", "n", "0", "false"):
            correct = 0
        elif answer:
            raise ValueError(f"{line['edge_id']}: write yes or no, not '{line['correct']}'")
        else:
            continue
        group = counts[status[line["edge_id"]]]
        group[0] += correct
        group[1] += 1
    return {key: (value[0], value[1]) for key, value in counts.items()}


def _known_entities() -> dict[str, GraphEntity]:
    """Names for every id. Rejected edges can point to entities that are not in the graph, so read the saved papers."""
    from .build import PaperGraph
    from .consolidate import merge_entities, same_entities

    directory = get_settings().data_dir / "graph" / "papers"
    found = [
        entity
        for path in sorted(directory.glob("*.json"))
        for entity in PaperGraph.model_validate_json(path.read_text(encoding="utf-8")).entities
    ]
    return {entity.entity_id: entity for entity in merge_entities(found, same_entities(found))}


@app.command()
def sample(
    out: Annotated[Path, typer.Option(help="CSV file to write.")] = Path("data/graph/audit.csv"),
    verified: Annotated[int, typer.Option(help="How many accepted edges.")] = 100,
    rejected: Annotated[int, typer.Option(help="How many rejected edges.")] = 40,
    seed: int = 7,
) -> None:
    """Write edges for a person to check."""
    if out.exists():
        raise typer.BadParameter(f"{out} exists and may hold your answers. Choose another name.")
    repository = Repository.from_url(get_settings().database_url)
    chosen = pick(repository.edges(), verified, rejected, seed)
    entities = _known_entities()
    evidence = repository.evidence([i for edge in chosen for i in edge.evidence_ids])
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8-sig", newline="") as file:  # the BOM makes Excel read UTF-8
        writer = csv.DictWriter(file, _COLUMNS)
        writer.writeheader()
        writer.writerows(row(edge, entities, evidence) for edge in chosen)
    typer.echo(f"Wrote {len(chosen)} edges to {out}. Fill in the column 'correct' with yes or no.")


@app.command()
def score(path: Annotated[Path, typer.Argument(help="The CSV with your answers.")]) -> None:
    """Compute precision from the filled-in file."""
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    status = {edge.edge_id: edge.status for edge in Repository.from_url(get_settings().database_url).edges()}
    if unknown := [line["edge_id"] for line in rows if line["edge_id"] not in status]:
        raise typer.BadParameter(f"{len(unknown)} edges are not in the current graph. Was it built again?")
    counts = judge(rows, status)
    for key, title in (
        (EdgeStatus.VERIFIED, "Precision of accepted edges"),
        (EdgeStatus.REJECTED, "Rejected edges that were correct"),
    ):
        good, n = counts[key]
        low, high = wilson(good, n)
        typer.echo(f"{title}: {good} of {n}" + (f" = {good / n:.2f} (95% CI {low:.2f} to {high:.2f})" if n else ""))


if __name__ == "__main__":
    app()
