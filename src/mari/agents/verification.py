"""Verification: checks every claim on its own against the passages it cites. Ordinary code first, the model last."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from itertools import batched
from typing import Any

from ..contracts.agents import DraftReport, HumanReview, VerificationResult
from ..contracts.evidence import EvidenceRecord
from ..contracts.mcp_tools import CheckQuoteInput
from ..contracts.report import CheckResult, Claim, ClaimKind, ClaimVerdict, VerdictLabel, VerificationCheck
from ..providers.llm import LLMError
from .checks import check_citation, check_numbers
from .context import BudgetExceeded, Scope, is_fatal
from .evidence_pack import EvidencePack
from .outputs import VerdictOutput, VerificationOutput
from .synthesis import claim_number, pack_of

_CLAIMS_PER_CALL = 10
_QUOTE_LIMIT = 4000
#: Claims with these labels are not shown to the reader.
REJECTED = frozenset({VerdictLabel.UNSUPPORTED, VerdictLabel.CONTRADICTED})


async def _check_quotes(scope: Scope, records: Sequence[EvidenceRecord]) -> dict[str, bool]:
    """Ask the server whether each quotation is really printed in its paper. Unanswered questions are left out."""

    async def check(record: EvidenceRecord) -> tuple[str, bool | None]:
        if not record.quote.strip():
            return record.evidence_id, None  # a figure without a caption quotes nothing
        request = CheckQuoteInput(paper_id=record.paper_id, quote=record.quote[:_QUOTE_LIMIT])
        answer = await scope.try_tool("check_quote", request, gathering=False)
        return record.evidence_id, answer.found if answer is not None else None

    answers = await asyncio.gather(*(check(r) for r in records))
    return {evidence_id: found for evidence_id, found in answers if found is not None}


def _quote_result(records: Sequence[EvidenceRecord], quotes: dict[str, bool]) -> CheckResult | None:
    """None when there is nothing to check: a figure without a caption quotes nothing."""
    results = [quotes.get(r.evidence_id) for r in records if r.quote.strip()]
    if not results:
        return None
    ok, detail = True, None
    if False in results:
        ok, detail = False, f"{results.count(False)} of {len(results)} quotations were not found in the paper."
    elif None in results:
        ok, detail = None, f"{results.count(None)} of {len(results)} quotations could not be checked."
    return CheckResult(check=VerificationCheck.QUOTE_IN_SOURCE, passed=ok, detail=detail)


def _by_claim(batch: Sequence[Claim], verdicts: Sequence[VerdictOutput]) -> dict[int, VerdictOutput] | None:
    """Match verdicts to claims by number. None when a number is not from this batch: the model then counted in its
    own way, and none of its numbers can be trusted. A claim with two different verdicts has none."""
    found: dict[int, VerdictOutput] = {}
    unclear = set()
    for verdict in verdicts:
        if found.setdefault(verdict.number, verdict).label != verdict.label:
            unclear.add(verdict.number)
    if found.keys() - {claim_number(c) for c in batch}:
        return None
    return {number: verdict for number, verdict in found.items() if number not in unclear}


async def _judge(
    scope: Scope, claims: Sequence[Claim], pack: EvidencePack, numbers: dict[str, CheckResult]
) -> dict[int, VerdictOutput]:
    """Does the cited text say what the claim says? Claims without an answer are missing from the result.

    The judge is told about numbers that the check could not settle, because it has the last word on them.
    """

    def line(claim: Claim) -> str:
        check = numbers[claim.claim_id]
        note = f" [note: {check.detail}]" if check.passed and check.detail else ""
        cited = ", ".join(pack.handles[e] for e in claim.evidence_ids)
        return f"{claim_number(claim)}. ({claim.kind.value}) {claim.text} [cites {cited}]{note}"

    async def judge(batch: Sequence[Claim]) -> dict[int, VerdictOutput]:
        lines = [line(c) for c in batch]
        cited = {e for c in batch for e in c.evidence_ids}
        try:
            for _ in range(2):
                output = await scope.ask(
                    "verification", VerificationOutput, claims="\n".join(lines), evidence=pack.render(cited)
                )
                if (verdicts := _by_claim(batch, output.verdicts)) is not None:
                    return verdicts
            await scope.note("wrong_numbers", f"{len(batch)} claims were not judged: the verdicts name other claims")
        except (LLMError, BudgetExceeded) as error:
            if is_fatal(error):
                raise
            code = error.code if isinstance(error, LLMError) else "budget"
            await scope.note(code, f"{len(batch)} claims were not judged: {error}")
        return {}

    results = await asyncio.gather(*(judge(batch) for batch in batched(claims, _CLAIMS_PER_CALL)))
    return {number: verdict for verdicts in results for number, verdict in verdicts.items()}


def combine(claim: Claim, checks: list[CheckResult], judged: VerdictOutput | None) -> ClaimVerdict:
    """Ordinary checks can lower the model's verdict. They never raise it."""
    failed = {c.check: c for c in checks if c.passed is False}
    skipped = [c for c in checks if c.passed is None]
    fix = judged.suggested_fix if judged else None

    def verdict(label: VerdictLabel, rationale: str) -> ClaimVerdict:
        return ClaimVerdict(claim_id=claim.claim_id, label=label, checks=checks, rationale=rationale, suggested_fix=fix)

    if check := failed.get(VerificationCheck.CITATION_EXISTS):
        return verdict(VerdictLabel.UNSUPPORTED, check.detail or "The claim has no source.")
    if judged is None:
        entailment = CheckResult(check=VerificationCheck.ENTAILMENT, passed=None, detail="Not judged.")
        checks = [*checks, entailment]
        rationale = "The sources exist, but it was not checked whether they support this statement."
        label = VerdictLabel.PARTIAL
    else:
        label, rationale = VerdictLabel(judged.label), judged.rationale
        passed = label is VerdictLabel.SUPPORTED
        checks = [*checks, CheckResult(check=VerificationCheck.ENTAILMENT, passed=passed)]
    if (check := failed.get(VerificationCheck.NUMBERS_IN_EVIDENCE)) and label is not VerdictLabel.CONTRADICTED:
        # A number that the source does not contain is the most harmful mistake here, however convincing it sounds.
        return verdict(VerdictLabel.UNSUPPORTED, f"{check.detail} {rationale}")
    if (check := failed.get(VerificationCheck.QUOTE_IN_SOURCE)) and label is VerdictLabel.SUPPORTED:
        return verdict(VerdictLabel.PARTIAL, f"{check.detail} {rationale}")
    if skipped and label is VerdictLabel.SUPPORTED:
        return verdict(VerdictLabel.PARTIAL, f"{' '.join(c.detail or 'Not checked.' for c in skipped)} {rationale}")
    return verdict(label, rationale)


def needs_revision(claim: Claim, verdict: ClaimVerdict) -> bool:
    if verdict.label is VerdictLabel.PARTIAL:
        # A gap is a hypothesis, so partial support is what it should have. A claim that is only partial because a
        # check could not be made needs that check, not a new text.
        return claim.kind is not ClaimKind.GAP and any(c.passed is False for c in verdict.checks)
    return verdict.label in REJECTED


async def verify(state: Any, scope: Scope) -> dict[str, Any]:
    draft: DraftReport = state["draft"]
    before: VerificationResult | None = state.get("verification")
    review: HumanReview | None = state.get("review")
    known = {v.claim_id: v for v in before.verdicts} if before else {}
    pending = [c for c in draft.claims if c.claim_id not in known]
    pack = pack_of(state, scope.config)
    records = {c.claim_id: [pack.by_id[e] for e in c.evidence_ids if e in pack.by_id] for c in pending}

    cited = {r.evidence_id: r for group in records.values() for r in group}
    quotes: dict[str, bool] = dict(state.get("quotes") or {})  # the same passage is looked up once in a run
    quotes |= await _check_quotes(scope, [r for r in cited.values() if r.evidence_id not in quotes])
    citations = {c.claim_id: check_citation(records[c.claim_id], len(c.evidence_ids)) for c in pending}
    numbers = {c.claim_id: check_numbers(c.text, records[c.claim_id]) for c in pending if records[c.claim_id]}
    judged = await _judge(scope, [c for c in pending if citations[c.claim_id].passed], pack, numbers)

    for claim in pending:
        own = records[claim.claim_id]
        checks = [citations[claim.claim_id]]
        if own:
            if (quote := _quote_result(own, quotes)) is not None:
                checks.append(quote)
            checks.append(numbers[claim.claim_id])
        known[claim.claim_id] = combine(claim, checks, judged.get(claim_number(claim)))

    may_revise = review is None and state.get("revision", 0) < scope.config.budget.max_revisions
    result = VerificationResult(
        verdicts=[known[c.claim_id] for c in draft.claims],
        revise=[c.claim_id for c in draft.claims if may_revise and needs_revision(c, known[c.claim_id])],
    )
    supported = sum(v.label is VerdictLabel.SUPPORTED for v in result.verdicts)
    scope.message = f"{supported} of {len(result.verdicts)} claims supported"
    return {"quotes": quotes, **record(state, result)}


def record(state: Any, result: VerificationResult) -> dict[str, Any]:
    """Also remember the first verdicts, and the last one on every claim, whether or not the claim is still there."""
    update: dict[str, Any] = {
        "verification": result,
        "last_verdicts": {v.claim_id: v for v in result.verdicts},
    }
    if state.get("first_verification") is None:
        update["first_verification"] = result
    return update


def unchecked(draft: DraftReport, before: VerificationResult | None) -> VerificationResult:
    """Used when the whole step failed: nothing may look verified."""
    known = {v.claim_id: v for v in before.verdicts} if before else {}
    return VerificationResult(
        verdicts=[
            known.get(c.claim_id) or combine(c, [check_citation([], 0)] if not c.evidence_ids else [], None)
            for c in draft.claims
        ]
    )
