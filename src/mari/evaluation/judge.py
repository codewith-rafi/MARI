"""Automatic grading by a language model. Supporting evidence only: human ratings decide.

Two calls per answer. One compares the answer with the answer key, the other compares each claim with the passages it
cites. Neither sees which condition wrote the answer, nor what the system's own verifier said.
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Callable, Sequence
from enum import StrEnum
from itertools import chain
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from ..config import PROJECT_ROOT, ModelEndpoint, Settings
from ..contracts.base import Contract, UtcDatetime, short_hash, utc_now
from ..contracts.benchmark import BenchmarkQuestion
from ..contracts.report import AnswerStatus, ResearchReport, VerdictLabel
from ..contracts.trace import AgentRole, LLMUsage
from ..prompts import load_prompt, render_evidence
from ..providers.llm import ChatModel, ChatRequest, LLMError
from .benchmark import answer_key_hash
from .records import CampaignStore, StoredAnswer, write_atomically
from .runner import PAUSE_CODES

PROMPT_SET = "eval_v1"
#: The system adds this note when its verifier removed claims. It would tell the rater which condition it is.
_VERIFIER_NOTE = re.compile(r"\s*\d+ drafted statements were left out[^.]*\.?")


class JudgeSettings(BaseSettings):
    """The judge is another model than the one it grades, so that it does not simply agree with itself.

    Set MARI_JUDGE_MODEL to change it. The address and key are those of the main model unless given separately.
    """

    model_config = SettingsConfigDict(env_prefix="MARI_JUDGE_", env_file=PROJECT_ROOT / ".env", extra="ignore")

    model: str = "deepseek-v4-pro"
    base_url: str | None = None
    api_key: SecretStr | None = None

    def endpoint(self, settings: Settings) -> ModelEndpoint:
        changes = {"model": self.model, "max_output_tokens": 8192}
        if self.base_url:
            changes["base_url"] = self.base_url
        if self.api_key:
            changes["api_key"] = self.api_key
        return settings.llm.model_copy(update=changes)


class Correctness(StrEnum):
    CORRECT = "correct"
    PARTLY = "partly"
    WRONG = "wrong"

    @property
    def score(self) -> float:
        return {"correct": 1.0, "partly": 0.5, "wrong": 0.0}[self.value]


class RubricItem(Contract):
    number: int = Field(ge=1)
    met: bool


class AnswerGrade(Contract):
    rubric: list[RubricItem]
    conflicts: list[str] = Field(description="Statements in the answer that contradict the reference answer.")
    correctness: Correctness
    reason: str = Field(description="One or two sentences.")


class ClaimCheck(Contract):
    claim_id: str
    label: VerdictLabel
    supporting_ids: list[str] = Field(description="Cited sources that support at least part of the claim.")
    stated_anywhere: bool = Field(description="Some source in the list, cited or not, states the whole claim.")


class ClaimChecks(Contract):
    claims: list[ClaimCheck]


class Judgement(Contract):
    """Stored per answer. ``basis`` changes when the answer, the answer key, the prompts or the judge change."""

    basis: str
    judge_model: str
    stand_in: bool
    grade: AnswerGrade | None = None
    claims: list[ClaimCheck] | None = None
    error: str | None = None
    usage: list[LLMUsage] = []
    judged_at: UtcDatetime


def answer_text(report: ResearchReport) -> str:
    """The answer as plain sentences, without citations, verdicts or tables, which would reveal the condition.

    Every filled cell of a table repeats a claim. Its other cells can say that a value was removed, so none are shown.
    """
    lines = [f"- {claim.text}" for claim in report.claims]
    if report.status is AnswerStatus.ABSTAINED:
        lines.insert(0, f"The system declined to answer: {report.abstention_reason}")
    elif missing := _VERIFIER_NOTE.sub("", report.abstention_reason or "").strip():
        lines.append(f"Not answered: {missing}")
    return "\n".join(lines)


def needs_judging(answer: StoredAnswer) -> bool:
    """Failures and refusals are scored by rule."""
    report = answer.result.report
    return report is not None and report.status is not AnswerStatus.ABSTAINED


def has_citations(answer: StoredAnswer) -> bool:
    report = answer.result.report
    return report is not None and any(claim.evidence_ids for claim in report.claims)


def grade_input(report: ResearchReport, question: BenchmarkQuestion) -> str:
    return json.dumps(
        {
            "question": question.question,
            "reference_answer": question.expected_answer,
            "rubric": {str(i): item for i, item in enumerate(question.rubric, 1)},
            "answer_to_grade": answer_text(report),
        },
        ensure_ascii=False,
        indent=1,
    )


def claims_input(report: ResearchReport) -> str:
    claims = [{"claim_id": c.claim_id, "text": c.text, "cites": c.evidence_ids} for c in report.claims]
    return f"{render_evidence(report.evidence)}\n\nClaims:\n{json.dumps(claims, ensure_ascii=False, indent=1)}"


def _input_key(prompt_name: str, text: str, model: str) -> str:
    return short_hash(load_prompt(prompt_name, PROMPT_SET).sha, text, model)


def input_keys(answer: StoredAnswer, question: BenchmarkQuestion, model: str) -> tuple[str, str]:
    """What the judge reads about this answer. Equal keys mean an equal task, whichever condition it came from."""
    report = answer.result.report
    assert report is not None
    return (
        _input_key("grade_answer", grade_input(report, question), model),
        _input_key("check_claims", claims_input(report), model),
    )


def judgement_basis(answer: StoredAnswer, question: BenchmarkQuestion, model: str) -> str:
    return short_hash(answer_key_hash(question), *input_keys(answer, question, model))


class Judge:
    def __init__(self, model: ChatModel, stand_in: bool = False) -> None:
        self._model = model
        self.name = model.name
        self.stand_in = stand_in
        #: Results by what the judge read. E6 often hands in E5's answer unchanged. Grading it twice would cost twice,
        #: and any difference between the two grades would be noise in the comparison.
        self._grades: dict[str, AnswerGrade] = {}
        self._checks: dict[str, list[ClaimCheck]] = {}

    def remember(self, judgement: Judgement, answer: StoredAnswer, question: BenchmarkQuestion) -> None:
        grade_key, claims_key = input_keys(answer, question, self.name)
        if judgement.grade:
            self._grades[grade_key] = judgement.grade
        if judgement.claims:
            self._checks[claims_key] = judgement.claims

    async def judge(self, answer: StoredAnswer, question: BenchmarkQuestion) -> Judgement:
        report = answer.result.report
        assert report is not None
        judgement = Judgement(
            basis=judgement_basis(answer, question, self.name),
            judge_model=self.name,
            stand_in=self.stand_in,
            judged_at=utc_now(),
        )
        usage: list[LLMUsage] = []
        problems = []
        grade_key, claims_key = input_keys(answer, question, self.name)
        if needs_judging(answer):
            try:
                known = self._grades.get(grade_key)
                judgement.grade = known or await self._grade(report, question, usage)
            except LLMError as error:
                problems.append(self._keep_or_raise(error, usage))
        if has_citations(answer):
            try:
                judgement.claims = self._checks.get(claims_key) or await self._check(report, usage)
            except LLMError as error:
                problems.append(self._keep_or_raise(error, usage))
        judgement.usage = usage
        judgement.error = "; ".join(problems) or None
        self.remember(judgement, answer, question)
        return judgement

    @staticmethod
    def _keep_or_raise(error: LLMError, usage: list[LLMUsage]) -> str:
        if error.code in PAUSE_CODES:
            raise error
        usage += error.usage
        return f"{error.code}: {error}"

    async def _grade(self, report: ResearchReport, question: BenchmarkQuestion, usage: list[LLMUsage]) -> AnswerGrade:
        grade, used = await self._model.structured(
            self._request("grade_answer", grade_input(report, question)), AnswerGrade
        )
        usage.append(used)
        if sorted(item.number for item in grade.rubric) != list(range(1, len(question.rubric) + 1)):
            raise LLMError("incomplete_grade", "the judge did not grade every rubric item exactly once")
        return grade

    async def _check(self, report: ResearchReport, usage: list[LLMUsage]) -> list[ClaimCheck]:
        checks, used = await self._model.structured(self._request("check_claims", claims_input(report)), ClaimChecks)
        usage.append(used)
        if sorted(c.claim_id for c in checks.claims) != sorted(c.claim_id for c in report.claims):
            raise LLMError("incomplete_check", "the judge did not check every claim exactly once")
        cites = {c.claim_id: set(c.evidence_ids) for c in report.claims}
        for check in checks.claims:
            check.supporting_ids = [i for i in dict.fromkeys(check.supporting_ids) if i in cites[check.claim_id]]
            if not cites[check.claim_id] and check.label in (VerdictLabel.SUPPORTED, VerdictLabel.PARTIAL):
                check.label = VerdictLabel.UNSUPPORTED  # nothing cited, so nothing supports it
        return checks.claims

    @staticmethod
    def _request(name: str, user: str) -> ChatRequest:
        prompt = load_prompt(name, PROMPT_SET)
        return ChatRequest(
            role=AgentRole.SYSTEM, prompt_name=name, prompt_sha=prompt.sha, system=prompt.text, user=user
        )


def judgement_path(store: CampaignStore, key: tuple[str, str]) -> Path:
    return store.directory / "judgements" / key[0] / f"{key[1]}.json"


def load_judgements(store: CampaignStore) -> dict[tuple[str, str], Judgement]:
    return {
        (path.parent.name, path.stem): Judgement.model_validate_json(path.read_text(encoding="utf-8"))
        for path in sorted((store.directory / "judgements").glob("*/*.json"))
    }


def to_judge(
    store: CampaignStore, questions: Sequence[BenchmarkQuestion], model: str
) -> list[tuple[StoredAnswer, BenchmarkQuestion]]:
    """Answers without an up-to-date judgement."""
    by_id = {q.question_id: q for q in questions}
    known = load_judgements(store)
    todo = []
    for key, answer in store.answers().items():
        question = by_id.get(key[1])
        if question is None or answer.result.report is None:
            continue
        if not needs_judging(answer) and not has_citations(answer):
            continue
        old = known.get(key)
        if old is None or old.error or old.basis != judgement_basis(answer, question, model):
            todo.append((answer, question))
    return todo


async def judge_all(
    store: CampaignStore,
    todo: Sequence[tuple[StoredAnswer, BenchmarkQuestion]],
    judge: Judge,
    parallel: int = 8,
    notify: Callable[[int, int], None] = lambda done, total: None,
) -> str | None:
    """Judge and store each answer. Returns why it stopped early, or None."""
    if store.campaign().stand_in != judge.stand_in:
        raise ValueError("a stand-in judge may only grade stand-in answers, and the reverse")
    answers, by_question = store.answers(), {question.question_id: question for _, question in todo}
    for key, old in load_judgements(store).items():
        question = by_question.get(key[1])
        if question is None or key not in answers or answers[key].result.report is None:
            continue
        if old.basis == judgement_basis(answers[key], question, judge.name):
            judge.remember(old, answers[key], question)
    # One worker takes all answers to a question, so that equal ones never run side by side.
    groups: dict[str, list[tuple[StoredAnswer, BenchmarkQuestion]]] = {}
    for item in todo:
        groups.setdefault(item[1].question_id, []).append(item)
    queue, done, stopped = iter(groups.values()), 0, None

    async def worker() -> None:
        nonlocal done, stopped
        for answer, question in chain.from_iterable(queue):
            if stopped:
                return
            try:
                judgement = await judge.judge(answer, question)
            except LLMError as error:
                stopped = f"{error} ({error.code})"
                return
            write_atomically(judgement_path(store, answer.key), judgement.model_dump_json(indent=1))
            done += 1
            notify(done, len(todo))

    async with asyncio.TaskGroup() as group:
        for _ in range(parallel):
            group.create_task(worker())
    return stopped
