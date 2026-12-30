"""Synthesis: writes the answer as separate claims, and rewrites the claims that a check or a person rejected."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from ..contracts.agents import (
    ClaimEdit,
    DraftReport,
    EvidenceFindings,
    HumanReview,
    MultimodalFindings,
    ResearchPlan,
    ReviewAction,
    VerificationResult,
)
from ..contracts.evidence import EvidenceRecord
from ..contracts.experiment import ExperimentConfig, RetrievalFactor
from ..contracts.report import (
    CellState,
    Claim,
    ClaimKind,
    ComparisonCell,
    ComparisonRow,
    ComparisonTable,
    ReportSection,
    VerdictLabel,
)
from ..providers.llm import LLMError
from .context import BudgetExceeded, RunFailed, Scope, is_fatal
from .evidence_pack import EvidencePack, build_pack
from .labels import safe_reason
from .outputs import ClaimOutput, DraftOutput, RevisionOutput, TableOutput

_MAX_CLAIMS = 20
_MAX_CLAIMS_AFTER_A_CUT = 8
#: What a cell without a value says. "Not reported" is a statement about the papers, so it is only used when it is true.
CELL_TEXT = {
    CellState.NOT_REPORTED: "not reported",
    CellState.NOT_SUPPORTED: "removed: not supported",
    CellState.REMOVED_IN_REVIEW: "removed in review",
}
#: The evidence agent leaves this when it broke down, which is different from having found nothing.
SEARCH_FAILED = "The search for this part failed."
_EMPTY_CELL = re.compile(
    r"\W*(?:not (?:reported|given|stated|available|applicable|specified)|n/?a|none|null|unknown)?\W*", re.IGNORECASE
)
_PARTS = {
    "search_passages": "The search for text passages",
    "search_visuals": "The search for figures and tables",
    "resolve_entity": "The knowledge graph",
    "query_graph": "The knowledge graph",
}


def pack_of(state: Any, config: ExperimentConfig) -> EvidencePack:
    return build_pack(
        state.get("findings") or {}, state.get("visual_findings") or {}, config.budget.max_evidence_tokens
    )


def claim_number(claim: Claim) -> int:
    return int(claim.claim_id.removeprefix("cl-"))


def _claim_id(number: int) -> str:
    return f"cl-{number:03d}"


def empty_cell(state: CellState) -> ComparisonCell:
    return ComparisonCell(text=CELL_TEXT[state], state=state)


def render_notes(
    plan: ResearchPlan | None,
    findings: dict[str, EvidenceFindings],
    visual: dict[str, MultimodalFindings],
    log: Sequence[str],
    not_searched: Sequence[str] = (),
) -> str:
    """What the writer should know about the search: the sub-questions, or the single agent's own steps."""
    if plan is None:
        return "\n".join(log) or "(none)"
    lines = []
    for sq in plan.sub_questions:
        found = findings.get(sq.sub_question_id)
        seen = visual.get(sq.sub_question_id)
        gap = ""
        if found and found.missing:
            # The text was judged before the figures were read, so what it lacked may be in a figure.
            looked = seen is not None and seen.evidence
            gap = " Not found in the text, but a figure or table was read for it: " if looked else " Still missing: "
            gap += found.missing
        lines.append(f"- {sq.text}{gap}")
    lines += [f"- {text} (This part was not looked up. Do not say that the papers lack it.)" for text in not_searched]
    if plan.comparison_columns:
        lines.append(f"Suggested columns for a comparison table: {', '.join(plan.comparison_columns)}")
    return "\n".join(lines)


async def _to_claims(
    items: Sequence[ClaimOutput], pack: EvidencePack, scope: Scope, needs_evidence: bool, first: int = 1
) -> tuple[list[Claim], dict[int, str]]:
    claims: list[Claim] = []
    ids: dict[int, str] = {}
    for item in items:
        evidence, unknown = pack.resolve(item.evidence) if needs_evidence else ([], [])
        if unknown:
            await scope.note("unknown_handle", f"a claim cited sources that do not exist: {unknown[:5]}")
        if needs_evidence and not evidence:
            await scope.note("uncited_claim", f"dropped, because it cites nothing: {item.text}")
            continue
        claim_id = _claim_id(first + len(claims))
        ids.setdefault(item.number, claim_id)
        claims.append(
            Claim(claim_id=claim_id, kind=ClaimKind(item.kind), text=item.text.strip(), evidence_ids=evidence)
        )
    return claims, ids


def to_table(table: TableOutput, claims: Sequence[Claim], ids: dict[int, str]) -> ComparisonTable | None:
    """Every filled cell belongs to a claim. ``labels.tidy`` later checks that it says what the claim says."""
    known = {claim.claim_id for claim in claims}
    rows = []
    for row in table.rows:
        cells = []
        for cell in row.cells[: len(table.columns)]:
            claim_id = ids.get(cell.claim or 0)
            if _EMPTY_CELL.fullmatch(cell.text):
                cells.append(empty_cell(CellState.NOT_REPORTED))
            elif claim_id not in known:
                cells.append(empty_cell(CellState.NOT_SUPPORTED))  # a value without a claim, or its claim was dropped
            else:
                cells.append(ComparisonCell(text=cell.text.strip(), claim_id=claim_id))
        cells += [empty_cell(CellState.NOT_REPORTED)] * (len(table.columns) - len(cells))
        if any(cell.claim_id for cell in cells):
            rows.append(ComparisonRow(subject=row.subject, cells=cells))
    return ComparisonTable(title=table.title, columns=table.columns, rows=rows) if rows else None


async def _to_draft(
    output: DraftOutput,
    pack: EvidencePack,
    scope: Scope,
    needs_evidence: bool,
    question: str,
    not_searched: Sequence[str] = (),
) -> DraftReport:
    items = output.claims[:_MAX_CLAIMS]
    claims, ids = await _to_claims(items, pack, scope, needs_evidence)
    texts = [c.text for c in claims] + [r.quote for r in pack.records]
    reason = safe_reason(output.not_answered, question, *texts)
    if output.not_answered and output.not_answered.strip() and reason is None:
        reason = "The evidence does not answer the whole question."
    parts = [reason, _not_searched(not_searched)]
    counts = {"left_out": len(items) - len(claims), "over_limit": len(output.claims) - len(items)}
    if counts["over_limit"]:
        await scope.note("claims_cut", f"{counts['over_limit']} statements were over the limit of {_MAX_CLAIMS}")
        parts.append(f"The answer reached its limit of {_MAX_CLAIMS} statements, so further ones are not shown.")
    if output.abstain:
        parts[0] = reason or "The evidence does not answer this question."
        return DraftReport(abstain=True, abstention_reason=_join(parts))
    if not claims:
        parts[0] = reason or "No statement could be tied to a source in the papers."
        return DraftReport(abstain=True, abstention_reason=_join(parts), **counts)
    sections, placed = [], set()
    for section in output.sections:
        chosen = [ids[n] for n in dict.fromkeys(section.claims) if n in ids and ids[n] not in placed]
        if chosen:
            placed.update(chosen)
            sections.append(ReportSection(heading=section.heading.strip() or "Answer", claim_ids=chosen))
    table = to_table(output.table, claims, ids) if output.table else None
    in_table = {cell.claim_id for row in table.rows for cell in row.cells} if table else set()
    if rest := [c.claim_id for c in claims if c.claim_id not in placed and c.claim_id not in in_table]:
        sections.append(ReportSection(heading="Other findings" if sections else "Answer", claim_ids=rest))
    return DraftReport(
        claims=claims, sections=sections, tables=[table] if table else [], abstention_reason=_join(parts), **counts
    )


def _join(parts: Sequence[str | None]) -> str | None:
    return " ".join(part for part in parts if part) or None


def _not_searched(questions: Sequence[str]) -> str | None:
    if not questions:
        return None
    return f"The question has too many parts for one run. Not looked up: {' '.join(questions)}"


def _notes(scope: Scope) -> list[str]:
    """What the reader has to know about the search itself."""
    calls = scope.meter.tool_calls
    answered = {_PARTS[c.tool] for c in calls if c.ok and c.tool in _PARTS}
    silent = [part for c in calls if (part := _PARTS.get(c.tool)) and part not in answered]
    notes = [f"{part} did not work, so it is not part of this answer." for part in dict.fromkeys(silent)]
    readings = scope.meter.reading_results
    if readings and all(readings):
        notes.append("Figures and tables were found, but none of them could be read.")
    if limits := [e.message for e in scope.meter.errors if e.code == "budget"]:
        notes.append(f"The search ended early: {limits[0].rsplit(': ', 1)[-1]}.")
    return notes


async def write_draft(state: Any, scope: Scope) -> dict[str, Any]:
    question = state["question"]
    if scope.config.factors.retrieval is RetrievalFactor.NONE:
        output = await scope.ask("direct", DraftOutput, question=question, max_claims=str(_MAX_CLAIMS))
        return _first(await _to_draft(output, EvidencePack([]), scope, needs_evidence=False, question=question))

    pack = pack_of(state, scope.config)
    findings = state.get("findings") or {}
    not_searched = state.get("not_searched") or []
    if not pack.records:
        # "The papers do not say" is only true when the papers were searched.
        searches = [c for c in scope.meter.tool_calls if c.tool == "search_passages"]
        if not any(c.ok for c in searches):
            code = "retrieval_unavailable" if searches else "not_searched"
            raise RunFailed(code, "No text search was completed, so the papers could not be read.")
        if any(f.missing == SEARCH_FAILED for f in findings.values()):
            raise RunFailed("search_incomplete", "A part of the search broke down, and the rest found nothing.")
        missing = safe_reason(" ".join(dict.fromkeys(f.missing for f in findings.values() if f.missing)), question)
        reason = _join(["No passage in the papers answers this question.", missing, _not_searched(not_searched)])
        return _first(DraftReport(abstain=True, abstention_reason=reason, notes=_notes(scope)))

    values = {
        "question": question,
        "notes": render_notes(
            state.get("plan"), findings, state.get("visual_findings") or {}, state.get("agent_log") or [], not_searched
        ),
        "evidence": pack.render(),
    }
    try:
        output = await scope.ask("synthesis", DraftOutput, max_claims=str(_MAX_CLAIMS), **values)
    except LLMError as error:
        if error.code != "truncated":
            raise
        await scope.note(error.code, "the answer was too long, so a shorter one was requested")
        output = await scope.ask("synthesis", DraftOutput, max_claims=str(_MAX_CLAIMS_AFTER_A_CUT), **values)
    draft = await _to_draft(output, pack, scope, needs_evidence=True, question=question, not_searched=not_searched)
    scope.message = "no answer" if draft.abstain else f"{len(draft.claims)} claims"
    return _first(draft.model_copy(update={"notes": _notes(scope)}))


def _first(draft: DraftReport) -> dict[str, Any]:
    return {"draft": draft, "first_draft": draft, "revision": 0}


# --- Changing a draft ------------------------------------------------------------------------------------------------


def remove_claims(draft: DraftReport, gone: set[str], state: CellState = CellState.NOT_SUPPORTED) -> DraftReport:
    """Take claims out of the draft and out of every section and table that shows them.

    What the papers do not support is counted. What a person takes out is counted by the review.
    """
    gone = gone & {c.claim_id for c in draft.claims}
    if not gone:
        return draft
    sections = [
        ReportSection(heading=s.heading, claim_ids=kept)
        for s in draft.sections
        if (kept := [c for c in s.claim_ids if c not in gone])
    ]
    tables = []
    for table in draft.tables:
        rows = [
            row.model_copy(update={"cells": [empty_cell(state) if c.claim_id in gone else c for c in row.cells]})
            for row in table.rows
        ]
        rows = [row for row in rows if any(cell.claim_id for cell in row.cells)]
        if rows:
            tables.append(table.model_copy(update={"rows": rows}))
    return draft.model_copy(
        update={
            "claims": [c for c in draft.claims if c.claim_id not in gone],
            "sections": sections,
            "tables": tables,
            "left_out": draft.left_out + len(gone) * (state is CellState.NOT_SUPPORTED),
        }
    )


def replace_claims(draft: DraftReport, new: dict[str, Claim]) -> DraftReport:
    """Swap in rewritten claims. ``labels.tidy`` replaces the table cells that no longer say the same."""
    return draft.model_copy(update={"claims": [new.get(c.claim_id, c) for c in draft.claims]})


def apply_edits(draft: DraftReport, edits: Sequence[ClaimEdit]) -> tuple[DraftReport, set[str]]:
    """Apply a person's edits. Returns the draft and the claims whose text changed."""
    known = {c.claim_id: c for c in draft.claims}
    gone = {e.claim_id for e in edits if e.action == "remove" and e.claim_id in known}
    new = {
        e.claim_id: known[e.claim_id].model_copy(update={"text": e.text.strip()})
        for e in edits
        if e.action == "rewrite" and e.claim_id in known and e.text and e.text.strip()
    }
    return remove_claims(replace_claims(draft, new), gone, CellState.REMOVED_IN_REVIEW), set(new)


def keep_verdicts(verification: VerificationResult | None, draft: DraftReport, changed: set[str]) -> dict[str, Any]:
    """A verdict is about one exact text. Changed claims lose theirs, so that only they are checked again."""
    if verification is None:
        return {}
    present = {c.claim_id for c in draft.claims} - changed
    verdicts = [v for v in verification.verdicts if v.claim_id in present]
    return {"verification": VerificationResult(verdicts=verdicts)}


def _problems(draft: DraftReport, verification: VerificationResult | None, only: set[str] | None) -> str:
    verdicts = {v.claim_id: v for v in verification.verdicts} if verification else {}
    lines = []
    for claim in draft.claims:
        if only is not None and claim.claim_id not in only:
            continue
        lines.append(f"{claim_number(claim)}. {claim.text}")
        verdict = verdicts.get(claim.claim_id)
        if verdict and verdict.label is not VerdictLabel.SUPPORTED:
            lines.append(f"   Problem ({verdict.label.value}): {verdict.rationale}")
            if verdict.suggested_fix:
                lines.append(f"   Suggestion: {verdict.suggested_fix}")
    return "\n".join(lines)


async def revise_draft(state: Any, scope: Scope) -> dict[str, Any]:
    """Rewrite or remove the claims that failed. All other claims stay exactly as they were checked."""
    draft: DraftReport = state["draft"]
    verification: VerificationResult | None = state.get("verification")
    review: HumanReview | None = state.get("review")
    by_person = review is not None and review.action is ReviewAction.REVISE
    done: dict[str, Any] = {"review": None, "revision": 0 if by_person else state.get("revision", 0) + 1}
    flagged = None if by_person else set(verification.revise if verification else [])
    pack = pack_of(state, scope.config)
    needs_evidence = scope.config.factors.retrieval is not RetrievalFactor.NONE

    try:
        output = await scope.ask(
            "revision",
            RevisionOutput,
            question=state["question"],
            claims=_problems(draft, verification, flagged),
            reviewer=(review.comment if by_person and review else None) or "(none)",
            evidence=pack.render(),
        )
    except (LLMError, BudgetExceeded) as error:
        if is_fatal(error):
            raise
        await scope.note(
            error.code if isinstance(error, LLMError) else "budget", f"the claims were not rewritten: {error}"
        )
        return {**done, **keep_verdicts(verification, draft, set())}

    known = {claim_number(c): c for c in draft.claims if flagged is None or c.claim_id in flagged}
    gone: set[str] = set()
    new: dict[str, Claim] = {}
    for change in output.changes:
        claim = known.get(change.number)
        if claim is None:
            continue
        if change.action == "remove":
            gone.add(claim.claim_id)
        elif change.text and change.text.strip():
            evidence, _ = pack.resolve(change.evidence)
            new[claim.claim_id] = claim.model_copy(
                update={"text": change.text.strip(), "evidence_ids": evidence or claim.evidence_ids}
            )
    if by_person:
        done["removed_in_review"] = (state.get("removed_in_review") or 0) + len(gone)
    how = CellState.REMOVED_IN_REVIEW if by_person else CellState.NOT_SUPPORTED
    draft = remove_claims(replace_claims(draft, new), gone, how)
    if by_person and output.new_claims:
        first = max((claim_number(c) for c in state["draft"].claims), default=0) + 1
        added, _ = await _to_claims(output.new_claims[:_MAX_CLAIMS], pack, scope, needs_evidence, first)
        if added:
            section = ReportSection(heading="Added after review", claim_ids=[c.claim_id for c in added])
            draft = draft.model_copy(
                update={
                    "claims": [*draft.claims, *added],
                    "sections": [*draft.sections, section],
                    "abstain": False,
                    # The earlier reason said that there is no answer. Now there is one.
                    "abstention_reason": None if draft.abstain else draft.abstention_reason,
                }
            )
    scope.message = f"{len(new)} claims rewritten, {len(gone)} removed"
    return {"draft": draft, **done, **keep_verdicts(verification, draft, set(new))}


def cited_records(claims: Sequence[Claim], pack: EvidencePack) -> list[EvidenceRecord]:
    cited = {e for c in claims for e in c.evidence_ids}
    return [r for r in pack.records if r.evidence_id in cited]
