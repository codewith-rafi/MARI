"""A made-up system under test, for trying and testing the whole procedure without a key, databases or papers.

All conditions behave alike on purpose, except that the checked one drops a random claim now and then. Any difference in
correctness that the report shows for this data is chance, and every file
made from it says STAND-IN.
"""

from __future__ import annotations

import json
import random
import uuid
from collections.abc import Sequence
from datetime import timedelta
from typing import Any

from ..contracts.agents import DraftReport, EvidenceFindings, SharedDraft, VerificationResult
from ..contracts.api import RunDetail, RunStatus, RunTotals
from ..contracts.base import BBox, utc_now
from ..contracts.benchmark import BenchmarkQuestion
from ..contracts.documents import PageRegion
from ..contracts.evidence import EvidenceKind, EvidenceRecord, SourceLocator
from ..contracts.experiment import ExperimentConfig, RetrievalFactor
from ..contracts.report import (
    AnswerStatus,
    CheckResult,
    Claim,
    ClaimKind,
    ClaimVerdict,
    ReportSection,
    ResearchReport,
    VerdictLabel,
    VerificationCheck,
)
from ..contracts.retrieval import RankedIds
from ..contracts.trace import AgentRole, LLMUsage, RunError, RunManifest, ToolCallRecord
from ..providers.llm import ChatRequest, ScriptedModel
from .matching import Found
from .records import ModelVersion
from .runner import DraftFailed

NAME = "stand-in"
_DISTRACTORS = 30


async def stand_in_version() -> ModelVersion:
    return ModelVersion(name=NAME, source="no real model", checked_at=utc_now())


class StandInCorpus:
    """Invented passages around the real answer key. Serves as ``Sources`` for the metrics."""

    def __init__(self, questions: Sequence[BenchmarkQuestion]) -> None:
        self._items: dict[str, Found] = {}
        self._pages: dict[tuple[str, int], str] = {}
        self.gold: dict[str, list[str]] = {}
        for question in questions:
            for gold in question.evidence:
                item = f"{gold.paper_id}-c{len(self._items):04d}"
                text = gold.quote or f"Stand-in text of {gold.label}."
                self._items[item] = Found(gold.paper_id, (gold.page,), text, gold.label)
                self._pages[gold.paper_id, gold.page] = f"{self._pages.get((gold.paper_id, gold.page), '')}\n{text}"
                self.gold.setdefault(question.question_id, []).append(item)
        self.distractors = [f"STANDIN{i}-c0000" for i in range(_DISTRACTORS)]
        for item in self.distractors:
            self._items[item] = Found(item.split("-")[0], (1,), f"Stand-in passage {item}.", None)
        self._records = {record.evidence_id: record for record in map(self.evidence, self._items)}

    def found(self, item_id: str) -> Found | None:
        return self._items.get(item_id)

    def page_text(self, paper_id: str, page: int) -> str:
        return self._pages.get((paper_id, page), "")

    def caption_page(self, element_id: str) -> int | None:
        return None

    def record(self, evidence_id: str) -> EvidenceRecord | None:
        return self._records.get(evidence_id)

    def image(self, element_id: str) -> str | None:
        return None

    def evidence(self, item_id: str) -> EvidenceRecord:
        found = self._items[item_id]
        element = f"{found.paper_id}-p{found.pages[0]:03d}-b{len(self._items) % 1000:03d}"
        region = PageRegion(page=found.pages[0], bbox=BBox(x0=0, y0=0, x1=1, y1=1))
        return EvidenceRecord(
            evidence_id=EvidenceRecord.make_id(found.paper_id, element, found.text),
            paper_id=found.paper_id,
            kind=EvidenceKind.TEXT,
            quote=found.text,
            locator=SourceLocator(paper_id=found.paper_id, element_id=element, regions=[region], label=found.label),
        )


class StandInAnswerer:
    stand_in = True

    def __init__(self, questions: Sequence[BenchmarkQuestion], corpus: StandInCorpus, seed: int = 0) -> None:
        self._questions = {q.question: q for q in questions}
        self._corpus = corpus
        self._seed = seed

    async def answer(self, question: str, config: ExperimentConfig, run_id: str) -> tuple[RunDetail, RankedIds]:
        return self._run(question, config, run_id)

    async def draft(self, question: str, configs: Sequence[ExperimentConfig], run_id: str) -> SharedDraft:
        base = configs[0]
        run, ranked = self._run(question, base, run_id)
        if run.report is None:
            raise DraftFailed({c.experiment_id: (self._as(run, c, run_id), ranked) for c in configs})
        report = run.report
        findings = EvidenceFindings(
            sub_question_id="sq-01", evidence=report.evidence, retrieved=ranked, sufficient=bool(report.claims)
        )
        return SharedDraft(
            draft_id=run_id,
            question=question,
            base_experiment_id=base.experiment_id,
            config_hashes={c.experiment_id: c.config_hash for c in configs},
            findings={"sq-01": findings},
            draft=DraftReport(
                claims=report.claims,
                sections=report.sections,
                abstain=report.status is AnswerStatus.ABSTAINED,
                abstention_reason=report.abstention_reason,
            ),
            usage=run.usage,
            tool_calls=run.tool_calls,
            latency_ms=run.totals.latency_ms,
            created_at=utc_now(),
        )

    async def finish(self, shared: SharedDraft, config: ExperimentConfig, run_id: str) -> tuple[RunDetail, RankedIds]:
        """The checked condition loses a random claim now and then, whatever the claim says."""
        now, draft = utc_now(), shared.draft
        rng = random.Random(f"{self._seed}:{config.experiment_id}:{self._questions[shared.question].question_id}")
        found = shared.findings["sq-01"]
        usage, claims, checked = list(shared.usage), list(draft.claims), None
        if config.factors.verification:
            usage.append(self._usage(rng, now))
            lost = rng.choice(claims).claim_id if len(claims) > 1 and rng.random() < 0.3 else None
            checked = VerificationResult(verdicts=[self._verdict(c.claim_id, c.claim_id != lost) for c in claims])
            claims = [c for c in claims if c.claim_id != lost]
        report = ResearchReport(
            question=shared.question,
            status=AnswerStatus.ABSTAINED if draft.abstain else AnswerStatus.ANSWERED,
            abstention_reason=draft.abstention_reason,
            claims=claims,
            sections=[ReportSection(heading="Stand-in", claim_ids=[c.claim_id for c in claims])] if claims else [],
            evidence=found.evidence,
        )
        run = RunDetail(
            run_id=run_id,
            question=shared.question,
            experiment_id=config.experiment_id,
            status=RunStatus.COMPLETED,
            created_at=now,
            finished_at=now,
            totals=RunTotals(llm_calls=len(usage), tool_calls=len(shared.tool_calls), latency_ms=shared.latency_ms),
            report=report,
            manifest=self._manifest(config),
            usage=usage,
            tool_calls=shared.tool_calls,
            first_draft=draft,
            first_verification=checked,
            verification=checked,
            evidence_shown=[e.evidence_id for e in found.evidence],
            shared_draft_id=shared.draft_id,
        )
        return run, found.retrieved

    @staticmethod
    def _verdict(claim_id: str, good: bool) -> ClaimVerdict:
        return ClaimVerdict(
            claim_id=claim_id,
            label=VerdictLabel.SUPPORTED if good else VerdictLabel.UNSUPPORTED,
            checks=[CheckResult(check=VerificationCheck.ENTAILMENT, passed=good)],
            rationale="Stand-in verdict.",
        )

    def _as(self, run: RunDetail, config: ExperimentConfig, draft_id: str) -> RunDetail:
        changes = {"experiment_id": config.experiment_id, "manifest": self._manifest(config)}
        return run.model_copy(update=changes | {"shared_draft_id": draft_id})

    def _run(self, question: str, config: ExperimentConfig, run_id: str) -> tuple[RunDetail, RankedIds]:
        known, now = self._questions[question], utc_now()
        rng = random.Random(f"{self._seed}:{config.experiment_id}:{known.question_id}")
        retrieves = config.factors.retrieval is not RetrievalFactor.NONE
        gold = [item for item in self._corpus.gold.get(known.question_id, []) if rng.random() < 0.8]
        ranking = rng.sample(self._corpus.distractors, 10) if retrieves else []
        for item in gold if retrieves else []:
            ranking.insert(rng.randrange(8), item)
        failed = rng.random() < 0.03
        report = None if failed else self._report(known, ranking, gold, rng)
        latency = rng.uniform(2_000, 20_000)
        usage = [self._usage(rng, now) for _ in range(rng.randint(1, 4))]
        calls = [self._tool_call(rng, now) for _ in range(rng.randint(1, 5))] if retrieves else []
        errors = [RunError(node="stand-in", code="invented", message="Invented failure", recovered=False, at=now)]
        run = RunDetail(
            run_id=run_id,
            question=question,
            experiment_id=config.experiment_id,
            status=RunStatus.FAILED if failed else RunStatus.COMPLETED,
            created_at=now,
            finished_at=now + timedelta(milliseconds=latency),
            totals=RunTotals(llm_calls=len(usage), tool_calls=len(calls), latency_ms=latency),
            report=report,
            manifest=self._manifest(config),
            usage=usage,
            tool_calls=calls,
            errors=errors if failed else [],
            evidence_shown=[e.evidence_id for e in report.evidence] if report else [],
        )
        return run, RankedIds(chunk_ids=ranking)

    def _report(
        self, question: BenchmarkQuestion, ranking: list[str], gold: list[str], rng: random.Random
    ) -> ResearchReport:
        if rng.random() < (0.8 if question.should_abstain else 0.08):
            reason = "Stand-in refusal."
            return ResearchReport(question=question.question, status=AnswerStatus.ABSTAINED, abstention_reason=reason)
        good = rng.random() < 0.6
        text = question.expected_answer if good else "Stand-in answer that is wrong."
        cited = [self._corpus.evidence(i) for i in (gold or ranking[:1]) if i in ranking]
        claims = [
            Claim(claim_id=f"cl-{i:03d}", kind=ClaimKind.FACT, text=t, evidence_ids=[e.evidence_id for e in cited])
            for i, t in enumerate((text, "Second stand-in claim."), 1)
        ]
        return ResearchReport(
            question=question.question,
            status=AnswerStatus.ANSWERED,
            claims=claims,
            sections=[ReportSection(heading="Stand-in", claim_ids=[c.claim_id for c in claims])],
            evidence=cited,
        )

    @staticmethod
    def _usage(rng: random.Random, now: Any) -> LLMUsage:
        return LLMUsage(
            call_id=uuid.uuid4().hex, role=AgentRole.SYNTHESIS, requested_model=NAME, served_model=NAME,
            prompt_name="none", prompt_sha="none", input_tokens=rng.randint(500, 5000),
            output_tokens=rng.randint(50, 800), latency_ms=1, cost_usd=0, started_at=now,
        )  # fmt: skip

    @staticmethod
    def _tool_call(rng: random.Random, now: Any) -> ToolCallRecord:
        ok = rng.random() < 0.95
        return ToolCallRecord(
            call_id=uuid.uuid4().hex, role=AgentRole.EVIDENCE, tool="search_passages", arguments={}, ok=ok,
            error_code=None if ok else "TIMEOUT", attempts=rng.choice([1, 1, 1, 2]), latency_ms=1, started_at=now,
        )  # fmt: skip

    @staticmethod
    def _manifest(config: ExperimentConfig) -> RunManifest:
        return RunManifest(
            experiment_id=config.experiment_id, config_hash=config.config_hash, corpus_version=NAME,
            corpus_sha256="0" * 64, index_version=NAME, llm=NAME, vlm=NAME, text_embedding=NAME, code_version=NAME,
        )  # fmt: skip


def stand_in_judge_model() -> ScriptedModel:
    """Fills in the judge's forms without looking at meaning."""

    def reply(request: ChatRequest) -> dict[str, Any]:
        if request.prompt_name == "grade_answer":
            data = json.loads(request.user)
            wrong = "Stand-in answer that is wrong" in data["answer_to_grade"]
            return {
                "rubric": [{"number": int(n), "met": not wrong} for n in data["rubric"]],
                "conflicts": [],
                "correctness": "wrong" if wrong else "correct",
                "reason": "Stand-in grade.",
            }
        claims = json.loads(request.user.split("\n\nClaims:\n", 1)[1])
        return {
            "claims": [
                {
                    "claim_id": c["claim_id"],
                    "label": "unsupported" if "stand-in" in c["text"].lower() else "supported",
                    "supporting_ids": [] if "stand-in" in c["text"].lower() else c["cites"],
                    "stated_anywhere": "stand-in" not in c["text"].lower(),
                }
                for c in claims
            ]
        }

    model = ScriptedModel(reply)
    model.name = NAME
    return model
