"""The real API with the sample papers and a scripted agent system, for the browser tests.

It shows that the interface and ``mari.api.app`` agree: PDFs, page overlays, evidence, access token, event stream,
resuming after a dropped connection, and human review. No model is called and no database server is needed.

    uv run python frontend/e2e/backend.py
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import sys
import tempfile
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pymupdf
import uvicorn
from pydantic import TypeAdapter

from mari.api.app import create_app
from mari.config import Settings
from mari.contracts.agents import HumanReview
from mari.contracts.api import (
    CreateRunRequest,
    ExperimentOverview,
    GraphView,
    RunDetail,
    RunEvent,
    RunList,
    RunStatus,
    RunSummary,
)
from mari.contracts.base import utc_now
from mari.contracts.corpus import CorpusPaper
from mari.contracts.documents import DocumentElement, PageInfo, ParsedDocument, ParserInfo
from mari.contracts.evidence import EvidenceRecord
from mari.contracts.mcp_tools import EntityMatch, ResolveEntityOutput
from mari.contracts.trace import RunError
from mari.db.repository import Repository

SAMPLE = Path(__file__).resolve().parents[1] / "sample"
PORT = int(os.environ.get("MARI_E2E_PORT", "8010"))
TOKEN = os.environ.get("MARI_E2E_TOKEN", "sample-token")
TURNED = {"SAMPLEA": (90, 270), "SAMPLEC": (180,)}
EVENT: TypeAdapter[Any] = TypeAdapter(RunEvent)


class ScriptedRuns:
    """A ``RunService`` that replays the sample run. It drops the first event stream half way, on purpose."""

    def __init__(self, data: dict[str, Any]) -> None:
        self.script, self.sample = data["script"], data["runs"]
        self.runs = {r["run_id"]: RunDetail.model_validate(r) for r in data["runs"]}
        self.log: dict[str, list[Any]] = {run_id: [] for run_id in self.runs}
        self.changed = asyncio.Condition()
        self.dropped: set[str] = set()
        self.tasks: set[asyncio.Task[None]] = set()

    async def _emit(self, run_id: str, body: dict[str, Any]) -> None:
        run = self.runs[run_id]
        event = EVENT.validate_python({**body, "seq": len(self.log[run_id]) + 1, "run_id": run_id, "at": utc_now()})
        self.log[run_id].append(event)
        if event.type in ("status", "plan", "report"):
            setattr(run, event.type, getattr(event, event.type))
        if event.type == "report":
            run.answer_status = event.report.status
            run.draft_version += 1
        if event.type == "status" and event.status.finished:
            run.finished_at = event.at
        async with self.changed:
            self.changed.notify_all()

    async def _play(self, run_id: str, require_review: bool) -> None:
        for body in self.script:
            await asyncio.sleep(0.05)
            if self.runs[run_id].status.finished:
                return
            if require_review and body.get("status") == "completed":
                body = {**body, "status": "awaiting_review"}
            await self._emit(run_id, body)

    async def create(self, request: CreateRunRequest) -> RunDetail:
        run_id = f"e2e-{len(self.runs)}"
        self.runs[run_id] = RunDetail(
            run_id=run_id,
            question=request.question,
            experiment_id=request.experiment_id,
            status=RunStatus.QUEUED,
            created_at=utc_now(),
        )
        self.log[run_id] = []
        task = asyncio.create_task(self._play(run_id, request.require_review))
        self.tasks.add(task)
        return self.runs[run_id]

    async def get(self, run_id: str) -> RunDetail | None:
        return self.runs.get(run_id)

    async def list(self, limit: int, offset: int) -> RunList:
        runs = sorted(self.runs.values(), key=lambda r: r.created_at, reverse=True)
        fields = set(RunSummary.model_fields)
        return RunList(
            runs=[RunSummary(**r.model_dump(include=fields)) for r in runs[offset : offset + limit]], total=len(runs)
        )

    async def review(self, run_id: str, review: HumanReview) -> RunDetail:
        run = self.runs[run_id]
        await self._emit(run_id, {"type": "status", "status": "queued"})
        if review.action == "reject":
            run.errors.append(
                RunError(node="review", code="rejected", message=review.comment or "", recovered=True, at=utc_now())
            )
        if review.action == "revise" and run.report:
            await self._emit(run_id, {"type": "report", "report": run.report.model_dump(mode="json")})
            await self._emit(run_id, {"type": "status", "status": "awaiting_review"})
            return run
        if review.action == "approve" and run.report:
            report = run.report.model_dump(mode="json")
            for edit in review.edits:
                if edit.action == "rewrite":
                    next(c for c in report["claims"] if c["claim_id"] == edit.claim_id)["text"] = edit.text
            await self._emit(run_id, {"type": "report", "report": report})
        await self._emit(
            run_id, {"type": "status", "status": "cancelled" if review.action == "reject" else "completed"}
        )
        return run

    async def cancel(self, run_id: str) -> RunDetail:
        await self._emit(run_id, {"type": "status", "status": "cancelled"})
        return self.runs[run_id]

    async def events(self, run_id: str, after_seq: int = 0) -> AsyncIterator[Any]:
        sent = after_seq
        while True:
            for event in self.log[run_id][sent:]:
                sent = event.seq
                yield event
                if sent == 20 and run_id not in self.dropped:
                    self.dropped.add(run_id)
                    return
            if self.runs[run_id].status.finished:
                return
            async with self.changed:
                if len(self.log[run_id]) <= sent:
                    await self.changed.wait()


def turned(source: Path, target: Path, *rotations: int) -> None:
    """The same pages, stored on their side with a rotation mark, as journals store wide tables. They look unchanged."""
    with pymupdf.open(source) as before, pymupdf.open() as after:
        for number, page in enumerate(before):
            rotation = rotations[number % len(rotations)]
            width, height = page.rect.width, page.rect.height
            size = (width, height) if rotation == 180 else (height, width)
            new = after.new_page(width=size[0], height=size[1])
            new.show_pdf_page(new.rect, before, number, rotate=rotation)
            new.set_rotation(rotation)
        after.save(target)


def main(directory: Path) -> None:
    data = json.loads((SAMPLE / "data.json").read_text(encoding="utf-8"))
    settings = Settings(
        _env_file=None,
        data_dir=directory,
        api_token=TOKEN,
        qdrant_url="http://127.0.0.1:1",
        neo4j_url="bolt://127.0.0.1:1",
    )
    repository = Repository.from_url(f"sqlite:///{(directory / 'e2e.db').as_posix()}")
    repository.create_schema()
    for paper_id, paper in data["papers"].items():
        folder = settings.papers_dir / paper_id
        (folder / "images").mkdir(parents=True)
        original = SAMPLE / "public" / "sample" / f"{paper_id}.pdf"
        if paper_id in TURNED:
            turned(original, folder / "original.pdf", *TURNED[paper_id])
        else:
            shutil.copy(original, folder / "original.pdf")
        for visual in paper["visuals"]:
            shutil.copy(SAMPLE / "public" / "sample" / f"{visual['element_id']}.png", folder / visual["image_path"])
        elements = [
            DocumentElement.model_validate(e) for page in data["pages"][paper_id].values() for e in page["elements"]
        ]
        repository.save_paper(
            CorpusPaper(
                paper_id=paper_id,
                title=paper["title"],
                authors=paper["authors"],
                year=paper["year"],
                license=paper["license"],
                pdf_url="https://example.org",
                pdf_sha256="0" * 64,
            ),
            ParsedDocument(
                schema_version="1.0",
                paper_id=paper_id,
                title=paper["title"],
                pdf_sha256="0" * 64,
                parser=ParserInfo(name="sample", version="1"),
                parsed_at=utc_now(),
                pages=[PageInfo.model_validate(p) for p in paper["page_info"]],
                elements=elements,
            ),
            [],
        )
    repository.save_evidence([EvidenceRecord.model_validate(e) for e in data["evidence"].values()])
    graph = GraphView.model_validate(data["graph"])

    async def find(name: str) -> ResolveEntityOutput:
        found = [e for e in graph.entities if name.lower() in e.name.lower()]
        return ResolveEntityOutput(matches=[EntityMatch(entity=e, score=1) for e in found])

    app = create_app(
        settings,
        repository,
        ScriptedRuns(data),
        graph=lambda entity_id, hops: graph,
        graph_search=find,
        experiments=lambda: ExperimentOverview.model_validate(data["experiments"]),
    )
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as name:
        sys.exit(main(Path(name)))
