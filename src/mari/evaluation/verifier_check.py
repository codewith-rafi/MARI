"""Tests the system's own verifier against people.

Conditions with verification store the verdicts on their first draft, also on the claims that were then left out. Here
the same verifier checks the rated claims of the conditions that ran without it, so that it is tested on more claims.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from ..agents.context import Meter, RunContext, Scope
from ..agents.verification import REJECTED, verify
from ..contracts.agents import DraftReport, EvidenceFindings
from ..contracts.base import Contract, UtcDatetime, utc_now
from ..contracts.experiment import ExperimentConfig
from ..contracts.report import ClaimVerdict, VerdictLabel
from ..contracts.trace import AgentRole, LLMUsage
from ..mcp_server.client import ToolClient
from ..prompts import load_prompt
from ..providers.llm import ChatModel
from .records import CampaignStore, StoredAnswer, write_atomically

Where = tuple[str, str, str]


class VerifierRun(Contract):
    """The verifier's verdicts on the rated claims of one answer."""

    run_id: str
    prompt_sha: str
    model: str
    verdicts: list[ClaimVerdict]
    usage: list[LLMUsage] = []
    checked_at: UtcDatetime


async def verify_claims(
    answer: StoredAnswer, claim_ids: set[str], config: ExperimentConfig, llm: ChatModel, tools: ToolClient
) -> tuple[list[ClaimVerdict], list[LLMUsage]]:
    report = answer.result.report
    assert report is not None
    claims = [claim for claim in report.claims if claim.claim_id in claim_ids]
    cited = {e for claim in claims for e in claim.evidence_ids}
    evidence = [record for record in report.evidence if record.evidence_id in cited]
    findings = EvidenceFindings(sub_question_id="sq-01", evidence=evidence, sufficient=True)
    context = RunContext(config=config, llm=llm, meter=Meter(config.budget), tools=tools)
    scope = Scope(context, AgentRole.VERIFICATION, "verification")
    result = await verify({"draft": DraftReport(claims=claims), "findings": {"sq-01": findings}}, scope)
    return result["verification"].verdicts, scope.usage


def _path(store: CampaignStore, key: tuple[str, str]) -> Path:
    return store.directory / "verifier" / key[0] / f"{key[1]}.json"


def load_verifier_runs(store: CampaignStore) -> dict[tuple[str, str], VerifierRun]:
    return {
        (p.parent.name, p.stem): VerifierRun.model_validate_json(p.read_text(encoding="utf-8"))
        for p in sorted((store.directory / "verifier").glob("*/*.json"))
    }


async def check_verifier(
    store: CampaignStore, rated: Mapping[Where, object], config: ExperimentConfig, llm: ChatModel, tools: ToolClient
) -> int:
    """Run the verifier on every rated claim that it has not seen yet. Returns how many answers were checked."""
    answers, known = store.answers(), load_verifier_runs(store)
    sha = load_prompt("verification", config.prompt_set).sha
    wanted: dict[tuple[str, str], set[str]] = {}
    for experiment_id, question_id, claim_id in rated:
        wanted.setdefault((experiment_id, question_id), set()).add(claim_id)
    checked = 0
    # A draft that was already checked in real use needs no second check.
    done_drafts = {a.result.shared_draft_id for a in answers.values() if a.result.first_verification}
    for key, claim_ids in sorted(wanted.items()):
        answer, old = answers.get(key), known.get(key)
        if (
            answer is None
            or answer.result.first_verification
            or (answer.result.shared_draft_id and answer.result.shared_draft_id in done_drafts)
        ):
            continue
        done = {v.claim_id for v in old.verdicts} if old else set()
        same = old and (old.run_id, old.prompt_sha, old.model) == (answer.result.run_id, sha, llm.name)
        if same and claim_ids <= done:
            continue
        verdicts, usage = await verify_claims(answer, claim_ids, config, llm, tools)
        run = VerifierRun(
            run_id=answer.result.run_id, prompt_sha=sha, model=llm.name, verdicts=verdicts, usage=usage,
            checked_at=utc_now(),
        )  # fmt: skip
        write_atomically(_path(store, key), run.model_dump_json(indent=1))
        checked += 1
    return checked


@dataclass(frozen=True)
class VerifierErrors:
    """Counts, not rates of all claims: rejected claims are rated more often than their share."""

    kept: int = 0
    kept_wrong: int = 0  # accepted, but a person says that the sources do not support them
    rejected: int = 0
    rejected_right: int = 0  # left out, but a person says that the sources fully support them


def count_errors(pairs: Iterable[tuple[VerdictLabel, VerdictLabel]]) -> VerifierErrors:
    """From (human, verifier) labels. 'Partly supported' is neither: such a claim is not left out."""
    kept, rejected = [], []
    for human, verdict in pairs:
        (rejected if verdict in REJECTED else kept).append(human)
    return VerifierErrors(
        len(kept),
        sum(human in REJECTED for human in kept),
        len(rejected),
        sum(human is VerdictLabel.SUPPORTED for human in rejected),
    )
