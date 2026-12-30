"""Checking every candidate relationship against the passage it cites.

First come checks that need no model: are both names printed there, is the number, and does the number stand in that
model's row of the table? What passes goes to a language model that sees only the statement and its evidence, not the
extraction. An edge is verified only if both agree. Rejected edges keep the reason in ``check_note``.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Literal

from pydantic import BaseModel

from ..contracts.documents import DocumentElement
from ..contracts.evidence import EvidenceKind, EvidenceRecord, normalise_for_match
from ..contracts.graph import EdgeStatus, EntityType, GraphEdge, GraphEntity, RelationType
from ..contracts.trace import AgentRole, LLMUsage
from ..prompts import load_prompt, render_evidence
from ..providers.llm import ChatModel, ChatRequest, LLMError
from .extract import _NUMBER, PROMPT_SET
from .names import is_mentioned, is_other_version, without_names
from .table_check import in_line_with

_R = RelationType
_BATCH = 8
_CHECKS_VERSION = 2  # raise it when a check in code changes, so that saved papers are checked again
_SELF_WORDS = ("ours", "our", "our model", "our method", "proposed", "proposed model", "proposed method", "this work")
_FREE_NAMES = frozenset({EntityType.PAPER, EntityType.AUTHOR, EntityType.FINDING})
_VERSIONED = frozenset({EntityType.MODEL, EntityType.DATASET})


class Verdict(BaseModel):
    number: int
    verdict: Literal["supported", "not_supported"]
    reason: str = ""


class Verdicts(BaseModel):
    verdicts: list[Verdict]


def statement(edge: GraphEdge, entities: Mapping[str, GraphEntity]) -> str:
    """The edge as a sentence that can be true or false."""
    source, target = entities[edge.source_id], entities[edge.target_id]
    a, b = source.name, target.name
    from_paper = source.type is EntityType.PAPER
    match edge.type:
        case _R.USES_MODEL if from_paper:
            return f"The paper runs the model {b} in its own work, as its own model, a component or a baseline."
        case _R.USES_MODEL:
            return f"The model {a} contains {b}, or was made by fine-tuning or extending {b}."
        case _R.TRAINED_ON:
            return f"The model {a} was trained, pre-trained or fine-tuned on the dataset {b}."
        case _R.EVALUATED_ON:
            return f"The model {a} was tested on the dataset {b}."
        case _R.ADDRESSES_TASK:
            return f"{'The paper' if from_paper else f'The model {a}'} addresses the task: {b}."
        case _R.COMPARES_WITH:
            return f"The results of {a} and {b} are compared with each other."
        case _R.STATES_FINDING:
            return f"The authors report this from their own work: {b}"
        case _R.REPORTS_METRIC if edge.result:
            text = f"The model {a} obtained {b} = {edge.result.raw_text}"
            if edge.result.dataset_id:
                text += f" on the dataset {entities[edge.result.dataset_id].name}"
            if edge.result.task_id:
                text += f" for the task {entities[edge.result.task_id].name}"
            return text + (f" ({edge.result.split} split)." if edge.result.split else ".")
    raise ValueError(f"{edge.type} has no statement")


#: What stands before the dash of '0.79-0.83' or '0.79 -0.83', but not before the minus of 'BLEU-4 -0.13'.
_MAYBE_RANGE = re.compile(r"[\w)%\]]$|(?:^|[\s(\[|])[-+]?\d*\.?\d+%?\s$")


def _numbers(text: str) -> list[tuple[float, str]]:
    """Every number without its sign, and the signs it can have: '-' may be a minus or the dash of a range."""
    text = normalise_for_match(text).replace("\u00b7", ".")
    found = []
    for match in _NUMBER.finditer(text):
        before = text[: match.start()]
        if match[0].startswith("-"):
            signs = "+-" if _MAYBE_RANGE.search(before) else "-"
        else:
            signs = "+-" if re.search(r"(?:^|\s)-\s$", before) else "+"
        found.append((float(match[0].replace(",", "").lstrip("+-")), signs))
    return found


def _is_printed(number: tuple[float, str], text: str, signed: bool = True) -> bool:
    """'.81' is '0.81', but 0.8 is not 0.81, and neither is -0.81."""
    value, signs = number
    return any(value == other and (not signed or set(signs) & set(printed)) for other, printed in _numbers(text))


def _name(entity: GraphEntity) -> list[str]:
    return [entity.name, *entity.aliases]


def _longer_names(entity: GraphEntity, entities: Mapping[str, GraphEntity]) -> list[str]:
    """Names of other things that contain this one: 'LLaVA-Med' for LLaVA. They do not count as a mention of it."""
    own = _name(entity)
    return [
        name
        for other in entities.values()
        if other.type is entity.type and other.entity_id != entity.entity_id
        for name in _name(other)
        if is_mentioned(own, name)
        and not is_mentioned([name], " | ".join(own))
        and all(is_other_version(entity.type, one, name) for one in own if is_mentioned([one], name))
    ]


class EdgeVerifier:
    def __init__(
        self,
        model: ChatModel,
        element: Callable[[str], DocumentElement | None],
        on_usage: Callable[[LLMUsage], None] | None = None,
        max_parallel: int = 4,
    ) -> None:
        """``element`` looks up a figure or table, normally ``Repository.element``."""
        self._model = model
        self._element = element
        self._on_usage = on_usage or (lambda _: None)
        self._slots = asyncio.Semaphore(max_parallel)
        self._prompt = load_prompt("verify", PROMPT_SET)
        self.version = f"{model.name}/{self._prompt.sha}/{_CHECKS_VERSION}"

    async def verify(
        self, entities: Sequence[GraphEntity], edges: Sequence[GraphEdge], evidence: Sequence[EvidenceRecord]
    ) -> list[GraphEdge]:
        """Return every edge as verified or rejected. A failed model call raises ``LLMError``: nothing is guessed."""
        by_id = {entity.entity_id: entity for entity in entities}
        records = {record.evidence_id: record for record in evidence}
        checked: list[GraphEdge] = []
        to_judge: list[GraphEdge] = []
        about: list[GraphEdge] = []
        for edge in edges:
            if edge.status is EdgeStatus.REJECTED:
                checked.append(edge)
            elif problem := await asyncio.to_thread(self.find_problem, edge, by_id, records):
                checked.append(_decide(edge, EdgeStatus.REJECTED, problem))
            elif edge.type is _R.ABOUT:
                about.append(edge)
            else:
                to_judge.append(edge)
        to_judge.sort(key=lambda edge: edge.evidence_ids)  # neighbours share evidence, which is then sent once
        batches = [to_judge[i : i + _BATCH] for i in range(0, len(to_judge), _BATCH)]
        for judged in await asyncio.gather(*(self._judge(batch, by_id, records) for batch in batches)):
            checked += judged
        # Whether a finding concerns a model it names needs no second opinion, but a rejected finding has no subject.
        accepted = {
            edge.target_id for edge in checked if edge.type is _R.STATES_FINDING and edge.status is EdgeStatus.VERIFIED
        }
        for edge in about:
            if edge.source_id in accepted:
                checked.append(_decide(edge, EdgeStatus.VERIFIED, "named in a verified finding"))
            else:
                checked.append(_decide(edge, EdgeStatus.REJECTED, "finding_rejected"))
        return checked

    def find_problem(
        self, edge: GraphEdge, entities: Mapping[str, GraphEntity], records: Mapping[str, EvidenceRecord]
    ) -> str | None:
        """The first check that fails, or None. No model is involved."""
        cited = [records[evidence_id] for evidence_id in edge.evidence_ids]
        text = "\n".join(record.quote for record in cited)
        involved = [edge.source_id, edge.target_id]
        if edge.result:
            involved += [i for i in (edge.result.dataset_id, edge.result.task_id) if i]
        for entity_id in involved:
            entity = entities[entity_id]
            if entity.type in _FREE_NAMES:
                continue
            printed = text
            if entity.type in _VERSIONED:
                printed = without_names(_longer_names(entity, entities), text)
            if not is_mentioned(_name(entity), printed):
                return f"name_not_in_evidence: {entity.name}"
        if edge.type is _R.STATES_FINDING:
            # 'Fell by 0.3' is a fair way to say -0.3, so signs are left to the model here.
            missing = [n for n in _numbers(entities[edge.target_id].name) if not _is_printed(n, text, signed=False)]
            return f"number_not_in_evidence: {missing[0][0]:g}" if missing else None
        if edge.result is None:
            return None
        number = (_numbers(edge.result.raw_text) or _numbers(str(edge.result.value)))[0]
        if not _is_printed(number, cited[0].quote):
            return f"number_not_in_evidence: {edge.result.raw_text}"
        if cited[0].kind is EvidenceKind.TABLE:
            element = self._element(cited[0].locator.element_id)
            if element and element.text.strip():
                model, metric = entities[edge.source_id], entities[edge.target_id]
                names = _name(model)
                if not is_mentioned(names, cited[0].quote):
                    names += _SELF_WORDS  # the name comes from another evidence record, so the row may say "Ours"
                groups = [
                    (names, _longer_names(model, entities)),
                    (_name(metric), _longer_names(metric, entities)),
                ]
                if not in_line_with(element, lambda cell: _is_printed(number, cell), groups):
                    return f"number_not_in_line_with_names: {edge.result.raw_text}"
        return None

    async def _judge(
        self, edges: list[GraphEdge], entities: Mapping[str, GraphEntity], records: Mapping[str, EvidenceRecord]
    ) -> list[GraphEdge]:
        cited = dict.fromkeys(evidence_id for edge in edges for evidence_id in edge.evidence_ids)
        lines = [
            f"{n}. {statement(edge, entities)} [evidence: {', '.join(edge.evidence_ids)}]"
            for n, edge in enumerate(edges, start=1)
        ]
        user = f"{render_evidence(records[i] for i in cited)}\n\nStatements to check:\n" + "\n".join(lines)
        request = ChatRequest(AgentRole.VERIFICATION, f"{PROMPT_SET}/verify", self._prompt.sha, self._prompt.text, user)
        async with self._slots:
            try:
                answer, usage = await self._model.structured(request, Verdicts)
            except LLMError as error:
                for spent in error.usage:
                    self._on_usage(spent)
                raise
        self._on_usage(usage)
        given: dict[int, list[Verdict]] = {}
        for verdict in answer.verdicts:
            given.setdefault(verdict.number, []).append(verdict)
        decided = []
        for n, edge in enumerate(edges, start=1):
            verdicts = given.get(n, [])
            if not verdicts:
                decided.append(_decide(edge, EdgeStatus.REJECTED, "no_verdict"))
            elif all(v.verdict == "supported" for v in verdicts):
                decided.append(_decide(edge, EdgeStatus.VERIFIED, _short(verdicts[0].reason)))
            else:
                reason = next(v.reason for v in verdicts if v.verdict != "supported")
                decided.append(_decide(edge, EdgeStatus.REJECTED, f"not_supported: {_short(reason)}"))
        return decided


def _short(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()[:200]


def _decide(edge: GraphEdge, status: EdgeStatus, note: str) -> GraphEdge:
    return edge.model_copy(update={"status": status, "check_note": note})
