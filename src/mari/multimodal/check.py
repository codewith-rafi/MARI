"""Check the vision model before relying on it: ``uv run python -m mari.multimodal.check``.

Fifteen real figures and tables from the corpus, with answers known in advance. None of them comes from a paper that the
benchmark's test questions use. One further crop is left out of this repository because that paper's licence forbids
derivatives. Costs a few cents at most.
"""

from __future__ import annotations

import json
import re
import shutil
import tempfile
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Annotated, Any

import typer
from pydantic import BaseModel

from ..config import Settings, get_settings
from ..contracts.base import BBox
from ..contracts.documents import DocumentElement, ElementKind, PageRegion
from ..contracts.trace import AgentRole, LLMUsage
from ..providers.llm import ChatModel, ChatRequest, LLMError, OpenAICompatibleModel
from ..providers.pricing import PriceTable
from ..runtime import run
from ..storage import PaperFiles
from .interpreter import VisualReadingResult, VlmInterpreter
from .numbers import Number, numbers_in

CASES = Path(__file__).parent / "check_cases"
#: Added to every question. An answer that lists several values cannot be scored.
SHORT = "Answer in a few words, with only what was asked for."
app = typer.Typer(add_completion=False)


class Question(BaseModel):
    question: str
    abstain: bool
    words: list[str]  # ways to write the right name or word
    others: list[str]  # wrong candidates. The one named first is taken as the answer
    names: list[str]  # names with a number in them, such as "Gemini 2.0", which is not a value
    numbers: list[float]  # accepted values. More than one when the figure and its caption round differently
    tolerance: float


class Case(BaseModel):
    element_id: str
    paper_id: str
    kind: ElementKind
    label: str
    caption: str
    page: int
    bbox: tuple[float, float, float, float]
    source: str
    questions: list[Question]

    def element(self) -> DocumentElement:
        x0, y0, x1, y1 = self.bbox
        return DocumentElement(
            element_id=self.element_id,
            paper_id=self.paper_id,
            kind=self.kind,
            order=0,
            region=PageRegion(page=self.page, bbox=BBox(x0=x0, y0=y0, x1=x1, y1=y1)),
            label=self.label,
            caption=self.caption,
            image_path=f"{self.element_id}.png",
        )


def load_cases() -> list[Case]:
    return [Case.model_validate(case) for case in json.loads((CASES / "cases.json").read_text(encoding="utf-8"))]


def is_correct(question: Question, result: VisualReadingResult) -> bool:
    """Judge the answer alone. The description may name the right value although the answer is wrong."""
    if question.abstain:
        return not result.answerable
    if not result.answerable or not result.answer:
        return False
    answer = re.sub(r"\s+", " ", result.answer.replace("\u2019", "'"))
    if question.words and not _names_first(question.words, question.others, answer.casefold()):
        return False
    if not question.numbers:
        return True
    given = _values(answer, question)
    return bool(given) and all(_is_accepted(number, question) for number in given)


def _names_first(right: list[str], wrong: list[str], answer: str) -> bool:
    """'Trainable, not frozen' answers 'trainable', and 'A, ahead of B' answers 'A'."""

    def first(words: list[str]) -> int:
        places = [m.start() for word in words if (m := re.search(rf"(?<!\w){re.escape(word.casefold())}", answer))]
        return min(places, default=len(answer))

    return first(right) < first(wrong)


def _values(answer: str, question: Question) -> list[Number]:
    """The values an answer gives, without confidence intervals, names and numbers repeated from the question."""
    for name in question.names:
        answer = re.sub(re.escape(name), " ", answer, flags=re.IGNORECASE)
    answer = re.sub(r"[(\[][^)\]]*\bCI\b[^)\]]*[)\]]", " ", answer)
    asked = {n.value for n in numbers_in(question.question)} - {Decimal(str(n)) for n in question.numbers}
    return [n for n in numbers_in(answer) if n.value not in asked]


def _is_accepted(number: Number, question: Question) -> bool:
    for expected in question.numbers:
        # 27.58% is right for 0.2758, but 0.2758% is not.
        value = float(number.value) / 100 if number.percent and expected < 1 else float(number.value)
        if abs(value - expected) <= question.tolerance + 1e-9:
            return True
    return False


async def run_cases(model: ChatModel, folder: Path, cases: list[Case]) -> tuple[list[dict[str, Any]], list[LLMUsage]]:
    for case in cases:
        target = folder / case.paper_id
        target.mkdir(parents=True, exist_ok=True)
        shutil.copy(CASES / f"{case.element_id}.png", target)
    interpreter = VlmInterpreter(model, PaperFiles(folder), lambda paper_id: [], folder / "tiles")
    rows: list[dict[str, Any]] = []
    spent: list[LLMUsage] = []
    for case in cases:
        for question in case.questions:
            row: dict[str, Any] = {
                "element_id": case.element_id,
                "kind": case.kind.value,
                "question": question.question,
                "expected": "abstain" if question.abstain else [*question.words[:1], *question.numbers],
                "estimate": question.tolerance > 0,
            }
            try:
                result = await interpreter.read(case.element(), f"{question.question} {SHORT}")
            except LLMError as error:
                spent += error.usage
                if error.code in ("no_api_key", "http_401", "http_402"):
                    raise
                row |= {"correct": False, "error": f"{error.code}: {error}"}
            else:
                spent += result.usage
                row |= {
                    "correct": is_correct(question, result),
                    "answer": result.answer or "no answer",
                    "description": result.interpretation.description,
                    "readings": [r.model_dump(mode="json") for r in result.interpretation.readings],
                }
            rows.append(row)
            typer.echo(f"  {'right' if row['correct'] else 'WRONG'}  {case.element_id}: {question.question}")
            if not row["correct"]:
                typer.echo(f"         expected {row['expected']}, got: {row.get('answer') or row.get('error')}")
    return rows, spent


async def json_mode_works(model: ChatModel) -> str:
    class Reply(BaseModel):
        highest_bar: str

    case = next(c for c in load_cases() if c.element_id == "PMC12623885-fig-2")
    request = ChatRequest(
        role=AgentRole.SYSTEM,
        prompt_name="check",
        prompt_sha="none",
        system="You read charts.",
        user="Which group has the highest bar?",
        images=[CASES / f"{case.element_id}.png"],
    )
    try:
        reply, _ = await model.structured(request, Reply)
    except LLMError as error:
        if error.code in ("no_api_key", "http_401", "http_402"):
            raise
        return f"no ({error.code}: {error}). The program then asks for JSON in plain text"
    return (
        "yes" if "radiolog" in reply.highest_bar.casefold() else f"accepted, but the answer was {reply.highest_bar!r}"
    )


@app.command()
def check(
    out: Annotated[Path | None, typer.Option(help="Where to save the full result as JSON.")] = None,
) -> None:
    """Ask the configured vision model 22 questions with known answers, and report what it got right."""
    settings: Settings = get_settings()
    out = out or settings.data_dir / "checks" / f"vision-{datetime.now(UTC):%Y%m%d-%H%M%S}.json"
    model = OpenAICompatibleModel(settings.vlm, PriceTable.load(settings.config_dir / "pricing.yaml"))

    async def work() -> tuple[str, list[dict[str, Any]], list[LLMUsage]]:
        typer.echo(f"Asking {settings.vlm.model} at {settings.vlm.base_url}")
        json_mode = await json_mode_works(model)
        typer.echo(f"JSON output together with an image: {json_mode}")
        with tempfile.TemporaryDirectory() as folder:
            rows, usage = await run_cases(model, Path(folder), load_cases())
        return json_mode, rows, usage

    try:
        json_mode, rows, usage = run(work())
    except LLMError as error:
        typer.echo(f"Stopped: {error}")
        raise typer.Exit(1) from error

    groups = {
        "Tables": [r for r in rows if r["kind"] == "table" and r["expected"] != "abstain"],
        "Figures with printed answers": [
            r for r in rows if r["kind"] == "figure" and not r["estimate"] and r["expected"] != "abstain"
        ],
        "Values estimated from a chart": [r for r in rows if r["estimate"]],
        "Questions the image cannot answer": [r for r in rows if r["expected"] == "abstain"],
    }
    typer.echo("")
    # The rules are strict: an answer with several values is wrong, even when one of them is right.
    typer.echo(
        "An answer marked WRONG may only be worded in an unexpected way. Compare it with the expected one above."
    )
    for name, group in groups.items():
        typer.echo(f"{name}: {sum(r['correct'] for r in group)} of {len(group)} right")
    costs = [u.cost_usd for u in usage]
    served = sorted({u.served_model for u in usage})
    if costs and None not in costs:
        typer.echo(f"Cost: ${sum(c for c in costs if c is not None):.4f}. Model reported by the server: {served}")
    out.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "at": datetime.now(UTC).isoformat(),
        "requested_model": settings.vlm.model,
        "served_models": served,
        "json_mode_with_images": json_mode,
        "rows": rows,
        "usage": [u.model_dump(mode="json") for u in usage],
    }
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    typer.echo(f"Full result: {out}")


if __name__ == "__main__":
    app()
