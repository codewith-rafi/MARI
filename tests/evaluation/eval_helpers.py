"""Small invented benchmark and answers for the tests of the evaluation."""

from __future__ import annotations

import uuid
from pathlib import Path

from mari.config import PROJECT_ROOT
from mari.contracts.api import RunDetail, RunStatus
from mari.contracts.base import BBox, utc_now
from mari.contracts.benchmark import BenchmarkQuestion, GoldEvidence, QuestionResult, QuestionType, Split
from mari.contracts.documents import PageRegion
from mari.contracts.evidence import EvidenceKind, EvidenceRecord, SourceLocator
from mari.contracts.experiment import ExperimentConfig, load_experiments
from mari.contracts.report import AnswerStatus, Claim, ClaimKind, ReportSection, ResearchReport
from mari.contracts.retrieval import RankedIds
from mari.contracts.trace import AgentRole, LLMUsage
from mari.evaluation.benchmark import question_hash
from mari.evaluation.records import STAND_IN_PREFIX, Campaign, CampaignStore, ModelVersion, StoredAnswer
from mari.evaluation.standin import StandInAnswerer, StandInCorpus

CONFIGS = load_experiments(PROJECT_ROOT / "configs" / "experiments")


def make_question(number: int = 1, kind: QuestionType = QuestionType.TEXT, **changes) -> BenchmarkQuestion:
    abstain = kind is QuestionType.UNANSWERABLE
    paper = f"PMC{number}"
    evidence = [
        GoldEvidence(paper_id=paper, page=2, quote=f"Model {number} reached an accuracy of 0.{number:02d} overall.")
    ]
    values = {
        "question_id": f"test-{kind.value.replace('_', '-')}-{number:02d}",
        "split": Split.TEST,
        "type": kind,
        "question": f"What accuracy did model {number} reach?",
        "expected_answer": "The papers do not say." if abstain else f"0.{number:02d}",
        "rubric": [] if abstain else [f"States 0.{number:02d}", "Says that it is accuracy"],
        "paper_ids": [paper],
        "evidence": [] if abstain else evidence,
        "should_abstain": abstain,
    }
    return BenchmarkQuestion.model_validate(values | changes)


def make_questions(texts: int = 4, unanswerable: int = 1) -> list[BenchmarkQuestion]:
    found = [make_question(n) for n in range(1, texts + 1)]
    return found + [make_question(50 + n, QuestionType.UNANSWERABLE) for n in range(unanswerable)]


def make_store(root: Path, questions, ids=("E0", "E1", "E2"), stand_in: bool = True) -> CampaignStore:
    name = f"{STAND_IN_PREFIX}t" if stand_in else "real"
    store = CampaignStore(root / name)
    store.create(
        Campaign(
            campaign_id=name,
            stand_in=stand_in,
            split=Split.TEST,
            experiments=[CONFIGS[i] for i in ids],
            question_ids=[q.question_id for q in questions],
            benchmark_sha256="0" * 64,
            seed=1,
            parallel=1,
            created_at=utc_now(),
        )
    )
    return store


def version(name: str = "v1") -> ModelVersion:
    return ModelVersion(name=name, source="test", checked_at=utc_now())


def make_evidence(
    paper: str,
    page: int,
    quote: str,
    label: str | None = None,
    element: str | None = None,
    kind: EvidenceKind = EvidenceKind.TEXT,
) -> EvidenceRecord:
    element = element or f"{paper}-p{page:03d}-b001"
    region = PageRegion(page=page, bbox=BBox(x0=0, y0=0, x1=1, y1=1))
    return EvidenceRecord(
        evidence_id=EvidenceRecord.make_id(paper, element, quote),
        paper_id=paper,
        kind=kind,
        quote=quote,
        locator=SourceLocator(paper_id=paper, element_id=element, regions=[region], label=label),
    )


def make_report(question: BenchmarkQuestion, text: str, evidence: list[EvidenceRecord]) -> ResearchReport:
    claim = Claim(claim_id="cl-001", kind=ClaimKind.FACT, text=text, evidence_ids=[e.evidence_id for e in evidence])
    return ResearchReport(
        question=question.question,
        status=AnswerStatus.ANSWERED,
        claims=[claim],
        sections=[ReportSection(heading="Answer", claim_ids=["cl-001"])],
        evidence=evidence,
    )


def make_refusal(question: BenchmarkQuestion) -> ResearchReport:
    return ResearchReport(question=question.question, status=AnswerStatus.ABSTAINED, abstention_reason="Not found.")


def make_answer(
    question: BenchmarkQuestion,
    experiment: str = "E1",
    report: ResearchReport | None = None,
    ranking: tuple[str, ...] = (),
    model: str = "v1",
    images: tuple[str, ...] = (),
    **result,
) -> StoredAnswer:
    config = CONFIGS[experiment]
    return StoredAnswer(
        campaign_id=f"{STAND_IN_PREFIX}t",
        stand_in=True,
        question_hash=question_hash(question),
        model_version=version(model),
        status=RunStatus.COMPLETED if report else RunStatus.FAILED,
        result=QuestionResult(
            question_id=question.question_id,
            run_id=f"r-{experiment}-{question.question_id}",
            manifest=StandInAnswerer._manifest(config),
            report=report,
            retrieved=RankedIds(chunk_ids=list(ranking), element_ids=list(images)),
            latency_ms=1000,
            finished_at=utc_now(),
            **result,
        ),
    )


def make_usage(cost: float | None = 0.01) -> LLMUsage:
    return LLMUsage(
        call_id=uuid.uuid4().hex, role=AgentRole.SYNTHESIS,
        requested_model="deepseek-flash", served_model="deepseek-flash",
        prompt_name="p", prompt_sha="s", input_tokens=1000, output_tokens=100, latency_ms=1, cost_usd=cost,
        started_at=utc_now(),
    )  # fmt: skip


class Answers:
    """The stand-in system, with a hook to change or break single answers."""

    def __init__(self, questions, change=None, stand_in: bool = True, on_draft=None) -> None:
        self.on_draft = on_draft
        self._inner = StandInAnswerer(questions, StandInCorpus(questions))
        self._change = change
        self.stand_in = stand_in
        self.asked: list[tuple[str, str]] = []

    async def answer(self, question: str, config: ExperimentConfig, run_id: str) -> tuple[RunDetail, RankedIds]:
        self.asked.append((question, config.experiment_id))
        run, ranked = await self._inner.answer(question, config, run_id)
        if run.status is RunStatus.FAILED:  # only the tests decide what fails
            run = run.model_copy(
                update={
                    "status": RunStatus.COMPLETED,
                    "errors": [],
                    "report": ResearchReport(question=question, status=AnswerStatus.ABSTAINED, abstention_reason="x"),
                }
            )
        if self._change:
            run = self._change(run, len(self.asked)) or run
        return run, ranked

    async def draft(self, question, configs, run_id):
        self.asked.append((question, "draft"))
        if self.on_draft:
            self.on_draft(len(self.asked))
        return await self._inner.draft(question, configs, run_id)

    async def finish(self, shared, config, run_id):
        self.asked.append((shared.question, config.experiment_id))
        run, ranked = await self._inner.finish(shared, config, run_id)
        if self._change:
            run = self._change(run, len(self.asked)) or run
        return run, ranked
