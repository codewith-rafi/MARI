"""Ask the vision model about one figure or table, then check every value it reports against the printed text."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from ..config import Settings
from ..contracts.documents import VISUAL_KINDS, DocumentElement, ElementKind
from ..contracts.evidence import VisualInterpretation
from ..contracts.trace import AgentRole, LLMUsage
from ..db.repository import Repository
from ..prompts import UNTRUSTED_NOTICE, fence_tag, load_prompt
from ..providers.llm import ChatModel, ChatRequest, LLMError
from ..storage import PaperFiles
from .checking import PaperText, check_readings
from .images import load_rgb, upright, views
from .outputs import VisualReply
from .pdf_text import PrintedWord, make_upright, region_size, turned_by, words_in_region
from .tables import TableGrid, holds_results

#: A program cuts the images out of the page, and the edges can be wrong.
_MAY_BE_CUT = (
    "A program cut it out of the page, so an edge can be missing. If the question is about something that is cut off, "
    "say so and do not guess."
)
ElementsOf = Callable[[str], Sequence[DocumentElement]]
MAX_VALUES = 40
_DESCRIBE = "What does it show? Report the main result and the values that support it."


def _turned(pdf: Path, element: DocumentElement) -> int:
    """Degrees clockwise by which an element is printed sideways.

    Labels in an upright figure can be mostly sideways, such as long names under bars. Its caption tells.
    """
    if element.kind is ElementKind.TABLE:
        return turned_by(pdf, element.region)
    return turned_by(pdf, element.caption_region) if element.caption_region else 0


@dataclass(frozen=True)
class VisualReadingResult:
    interpretation: VisualInterpretation
    answerable: bool
    usage: list[LLMUsage]
    answer: str | None = None
    """The model's answer alone. ``interpretation.description`` also holds what it says about the image."""


class VlmInterpreter:
    """Implements ``VisualInterpreter``. Use ``read`` when token use and answerability matter."""

    def __init__(
        self,
        model: ChatModel,
        files: PaperFiles,
        elements_of: ElementsOf,
        tiles: Path,
        *,
        prompt_set: str = "v1",
        role: AgentRole = AgentRole.MULTIMODAL,
    ) -> None:
        self._model = model
        self._files = files
        self._elements_of = elements_of
        self._tiles = tiles
        self._prompt_set = prompt_set
        self._role = role
        self._json_mode = True

    @classmethod
    def from_settings(
        cls, settings: Settings, repository: Repository, model: ChatModel, *, prompt_set: str = "v1"
    ) -> VlmInterpreter:
        return cls(
            model,
            PaperFiles(settings.papers_dir),
            repository.elements,
            settings.data_dir / "cache" / "tiles",
            prompt_set=prompt_set,
        )

    async def interpret(self, element: DocumentElement, question: str | None = None) -> VisualInterpretation:
        return (await self.read(element, question)).interpretation

    async def read(self, element: DocumentElement, question: str | None = None) -> VisualReadingResult:
        if element.kind not in VISUAL_KINDS:
            raise ValueError(f"{element.element_id} is not a figure or a table")
        is_table = element.kind is ElementKind.TABLE
        grid = TableGrid(element.table) if element.table and element.table.is_structured else None
        images = await asyncio.to_thread(self._images, element, grid)
        if not images and grid is None:
            raise LLMError("no_image", f"{element.element_id} has neither an image nor table cells to read")

        prompt = load_prompt("visual_table" if is_table else "visual_figure", self._prompt_set)
        request = ChatRequest(
            role=self._role,
            prompt_name=prompt.name,
            prompt_sha=prompt.sha,
            system=prompt.text,
            user=_message(element, grid, question, len(images)),
            images=images,
        )
        reply, usage = await self._ask(request)
        paper = await asyncio.to_thread(self._paper_text, element)
        interpretation = VisualInterpretation(
            element_id=element.element_id,
            model=usage[-1].served_model,
            prompt_sha=prompt.sha,
            question=question,
            description=_description(reply, question, is_table),
            readings=check_readings(reply.values[:MAX_VALUES], paper),
        )
        answer = reply.answer.strip() if reply.answer and _answers(reply) else None
        return VisualReadingResult(interpretation, question is None or _answers(reply), usage, answer)

    def _images(self, element: DocumentElement, grid: TableGrid | None) -> list[Path]:
        path = self._files.image(element)
        if path is None or not path.is_file():
            return []
        path = upright(path, self._turned(element, path), self._tiles)
        # With the cells available as text, small print in the image no longer decides the answer.
        return [path] if grid is not None else views(path, self._tiles)

    def _turned(self, element: DocumentElement, image: Path) -> int:
        pdf = self._files.pdf(element.paper_id)
        if not pdf.is_file():
            return 0
        turned = _turned(pdf, element)
        if turned == 0:
            return 0
        # The parser may have put the crop upright already. Then its shape no longer matches the region on the page.
        width, height = region_size(pdf, element.region)
        size = load_rgb(image).size
        return turned if (size[0] > size[1]) == (width > height) else 0

    def _paper_text(self, element: DocumentElement) -> PaperText:
        words: list[PrintedWord] = []
        pdf = self._files.pdf(element.paper_id)
        if pdf.is_file():
            words = make_upright(words_in_region(pdf, element.region), _turned(pdf, element))
        return PaperText(element, self._elements_of(element.paper_id), words)

    async def _ask(self, request: ChatRequest) -> tuple[VisualReply, list[LLMUsage]]:
        """JSON mode first. DeepSeek does not document it for requests with images, so there is a way around it."""
        if self._json_mode:
            try:
                reply, usage = await self._model.structured(request, VisualReply)
                return reply, [usage]
            except LLMError as error:
                # A plain request tells us whether JSON mode was the problem or the request itself.
                if error.code != "http_400" or not request.images:
                    raise
        reply, usages = await self._ask_in_plain_text(request)
        self._json_mode = self._json_mode and not request.images
        return reply, usages

    async def _ask_in_plain_text(self, request: ChatRequest) -> tuple[VisualReply, list[LLMUsage]]:
        schema = json.dumps(VisualReply.model_json_schema(), ensure_ascii=False)
        plain = ChatRequest(
            role=request.role,
            prompt_name=request.prompt_name,
            prompt_sha=request.prompt_sha,
            system=f"{request.system}\n\nReply with one JSON object and nothing else. It must match this JSON Schema:\n"
            f"{schema}",
            user=request.user,
            images=request.images,
        )
        spent: list[LLMUsage] = []
        for _ in range(2):
            try:
                text, usage = await self._model.text(plain)
            except LLMError as error:
                raise LLMError(error.code, str(error), [*spent, *error.usage]) from error
            spent.append(usage)
            try:
                return VisualReply.model_validate_json(text[text.find("{") : text.rfind("}") + 1]), spent
            except ValidationError:
                continue
        raise LLMError("invalid_output", "the reply does not match VisualReply", spent)


def _message(element: DocumentElement, grid: TableGrid | None, question: str | None, images: int) -> str:
    kind = element.kind.value
    printed = [part for part in (element.label, element.caption) if part]
    if grid is not None:
        printed.append(grid.to_text())
    elif element.kind is ElementKind.TABLE and element.text:
        printed.append(element.text[:24_000])
    if element.footnote:
        printed.append(f"Notes: {element.footnote}")
    body = "\n\n".join(printed) or "(no caption was found)"
    tag = fence_tag("paper", body)
    if images > 1:
        shown = f"The first image shows the {kind}. The other {images - 1} are enlarged parts of it. {_MAY_BE_CUT}"
    elif images == 1:
        shown = f"The image shows the {kind}. {_MAY_BE_CUT}"
    else:
        shown = "No image is available. Use the text."
    if element.kind is ElementKind.TABLE and _lacks_header(element, grid):
        shown += " The program found no header row in the text: every row there is data. "
        shown += "Take column names from the image only, and if it shows none either, do not guess what a column means."
    return (
        f"{UNTRUSTED_NOTICE.format(tag=tag)}\n<{tag}>\n{body}\n</{tag}>\n\n{shown}\n\nQuestion: {question or _DESCRIBE}"
    )


def _lacks_header(element: DocumentElement, grid: TableGrid | None) -> bool:
    if grid is not None:
        return grid.header_rows == 0
    first = next((line for line in element.text.splitlines() if line.strip()), "")
    return holds_results([cell.strip() for cell in first.split("|")])


def _answers(reply: VisualReply) -> bool:
    return reply.answerable and bool(reply.answer and reply.answer.strip())


def _description(reply: VisualReply, question: str | None, is_table: bool) -> str:
    if question is None:
        parts = [reply.description, reply.answer if reply.answer not in (None, reply.description) else None]
    elif _answers(reply):
        parts = [reply.answer, reply.description]
    else:
        parts = [f"The {'table' if is_table else 'figure'} does not answer this question.", reply.description]
    return " ".join(part.strip() for part in parts if part and part.strip())
