"""Builds the final report from the draft and the verdicts. No model is involved."""

from __future__ import annotations

from typing import Any

from ..contracts.agents import DraftReport, ReviewAction, VerificationResult
from ..contracts.experiment import ExperimentConfig, RetrievalFactor
from ..contracts.report import (
    AnswerStatus,
    ClaimKind,
    ResearchReport,
    VerdictLabel,
    VisualExplanation,
)
from .checks import rests_on_a_reading
from .context import Scope
from .evidence_pack import EvidencePack, is_visual
from .labels import tidy
from .synthesis import cited_records, pack_of, remove_claims
from .verification import REJECTED

_NOTHING_SUPPORTED = "None of the statements that were drafted could be supported by the papers."


def build_report(
    question: str,
    draft: DraftReport,
    verification: VerificationResult | None,
    pack: EvidencePack,
    *,
    keep_rejected: bool = False,
    removed_in_review: int = 0,
) -> ResearchReport:
    """Leave out what failed its check, and abstain when nothing is left.

    ``keep_rejected`` is for a person who approved the answer: what they kept stays, with its verdict next to it.
    """
    verdicts = {v.claim_id: v for v in verification.verdicts} if verification else {}
    rejected = set() if keep_rejected else {c for c, v in verdicts.items() if v.label in REJECTED}
    shown = tidy(remove_claims(draft, rejected), question, pack)
    notes = list(shown.notes)
    if removed_in_review:
        notes.append(f"Statements removed in review: {removed_in_review}.")
    counted: dict[str, Any] = {"left_out": shown.left_out + shown.over_limit + removed_in_review, "notes": notes}
    if not shown.claims:
        reason = shown.abstention_reason if draft.abstain else None
        if reason is None:
            removed = "The reviewer removed every statement." if removed_in_review else "The answer has no statement."
            reason = _NOTHING_SUPPORTED if shown.left_out else removed
        return ResearchReport(question=question, status=AnswerStatus.ABSTAINED, abstention_reason=reason, **counted)

    missing = shown.abstention_reason
    if shown.left_out:
        # The blind rating removes this sentence by its wording, because it hints at the condition.
        sentence = f"{shown.left_out} drafted statements were left out, because the papers do not support them."
        missing = f"{missing} {sentence}" if missing else sentence
    claims = [
        c.model_copy(update={"unconfirmed_reading": rests_on_a_reading(c, cited)})
        for c in shown.claims
        for cited in [[pack.by_id[e] for e in c.evidence_ids if e in pack.by_id]]
    ]
    visuals: dict[str, list[str]] = {}
    for claim in shown.claims:
        for evidence_id in claim.evidence_ids:
            record = pack.by_id.get(evidence_id)
            if record and is_visual(record) and (record.interpretation or claim.kind is ClaimKind.VISUAL):
                shown_for = visuals.setdefault(record.locator.element_id, [])
                if claim.claim_id not in shown_for:
                    shown_for.append(claim.claim_id)
    kept = [verdicts[c.claim_id] for c in shown.claims if c.claim_id in verdicts]
    supported = sum(v.label is VerdictLabel.SUPPORTED for v in kept)
    return ResearchReport(
        question=question,
        status=AnswerStatus.PARTIAL if missing else AnswerStatus.ANSWERED,
        abstention_reason=missing,
        claims=claims,
        verdicts=kept,
        sections=shown.sections,
        tables=shown.tables,
        visuals=[VisualExplanation(element_id=e, claim_ids=c) for e, c in visuals.items()],
        evidence=cited_records(shown.claims, pack),
        **counted,
        confidence=supported / len(kept) if kept else None,
    )


def _pack(state: Any, config: ExperimentConfig) -> EvidencePack:
    return EvidencePack([]) if config.factors.retrieval is RetrievalFactor.NONE else pack_of(state, config)


async def assemble(state: Any, scope: Scope) -> dict[str, Any]:
    review = state.get("review")
    removed = state.get("removed_in_review") or 0
    report = build_report(
        state["question"],
        state["draft"],
        state.get("verification"),
        _pack(state, scope.config),
        keep_rejected=review is not None and review.action is ReviewAction.APPROVE,
        removed_in_review=removed,
    )
    scope.message = f"{len(report.claims)} claims in the answer"
    if report.left_out:
        scope.message += f", {report.left_out} left out"
    return {"report": report}
