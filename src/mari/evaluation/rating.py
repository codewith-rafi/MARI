"""Blind rating by people.

``export_sheet`` writes one HTML file that works offline in any browser. It shows a question, the answer key and every
different answer to it, in random order and without anything that gives the condition away. The rater downloads a JSON
file at the end, and ``load_ratings`` joins it with the key, which stays in a separate file.
"""

from __future__ import annotations

import json
import random
from collections.abc import Sequence
from pathlib import Path

from ..agents.verification import REJECTED
from ..contracts.base import Contract, UtcDatetime, short_hash, utc_now
from ..contracts.benchmark import BenchmarkQuestion, HumanRating
from ..contracts.evidence import EvidenceKind, EvidenceRecord
from ..contracts.report import Claim, VerdictLabel
from .benchmark import answer_key_hash
from .judge import answer_text
from .matching import Sources
from .metrics import rule_correctness
from .records import STAND_IN_NOTICE, CampaignError, CampaignStore, StoredAnswer, StoredDraft, write_atomically

#: Added to the name of a person who rates the same answers again, to measure consistency.
AGAIN = " (second time)"
REPEATED_QUESTIONS = 20
_TEMPLATE = Path(__file__).with_name("rating_sheet.html")
Key = tuple[str, str]


class ClaimRating(Contract):
    """A person's label for one claim and its citations. Used to test the automatic checkers."""

    blind_code: str
    rater: str
    label: VerdictLabel
    comment: str | None = None


class RatingFile(Contract):
    """What the browser saves."""

    campaign_id: str
    rater: str
    saved_at: UtcDatetime
    answers: list[HumanRating] = []
    claims: list[ClaimRating] = []


class BlindKey(Contract):
    """Which answers and claims are behind each code. Do not open it before rating is finished."""

    answers: dict[str, list[tuple[str, str]]] = {}
    claims: dict[str, list[tuple[str, str, str]]] = {}


def _answer_code(campaign_id: str, question: BenchmarkQuestion, text: str) -> str:
    """The same text gets the same code in every export, so ratings stay valid when more answers arrive."""
    return "a" + short_hash("answer", campaign_id, answer_key_hash(question), text)[:10]


def _key_path(store: CampaignStore) -> Path:
    return store.directory / "ratings" / "blind-key.json"


def load_key(store: CampaignStore) -> BlindKey:
    path = _key_path(store)
    return BlindKey.model_validate_json(path.read_text(encoding="utf-8")) if path.is_file() else BlindKey()


def _answer_items(
    campaign_id: str, questions: Sequence[BenchmarkQuestion], answers: dict[Key, StoredAnswer], key: BlindKey
) -> list[dict[str, object]]:
    items = []
    for question in questions:
        texts: dict[str, list[Key]] = {}
        for answer_key, answer in answers.items():
            if answer_key[1] == question.question_id and rule_correctness(answer, question) is None:
                assert answer.result.report is not None
                texts.setdefault(answer_text(answer.result.report), []).append(answer_key)
        if not texts:
            continue
        shown = []
        for text, keys in texts.items():
            code = _answer_code(campaign_id, question, text)
            key.answers[code] = keys
            shown.append({"code": code, "text": text})
        random.Random(f"{campaign_id}:{question.question_id}").shuffle(shown)
        items.append(
            {
                "question_id": question.question_id,
                "question": question.question,
                "expected": question.expected_answer,
                "rubric": question.rubric,
                "evidence": [
                    f"{e.paper_id}, page {e.page}" + (f", {e.label}" if e.label else "") for e in question.evidence
                ],
                "answers": shown,
            }
        )
    random.Random(campaign_id).shuffle(items)
    return items


def rated_claims(answer: StoredAnswer) -> list[Claim]:
    """The claims a person may be asked about.

    Where the system checked its first draft, this is the whole draft. The report leaves out what was rejected, so it
    cannot show whether a rejected claim was right.
    """
    result = answer.result
    if result.first_verification and result.first_draft:
        return result.first_draft.claims
    return result.report.claims if result.report else []


def first_verdicts(answer: StoredAnswer) -> dict[str, VerdictLabel]:
    verification = answer.result.first_verification
    return {v.claim_id: v.label for v in verification.verdicts} if verification else {}


def evidence_of(answer: StoredAnswer, draft: StoredDraft | None) -> dict[str, EvidenceRecord]:
    """The evidence behind the draft and the report of one answer, as far as it was stored."""
    known: dict[str, EvidenceRecord] = {}
    if draft and draft.shared.draft_id == answer.result.shared_draft_id:
        findings = [*draft.shared.findings.values(), *draft.shared.visual_findings.values()]
        known = {record.evidence_id: record for f in findings for record in f.evidence}
    return known | {r.evidence_id: r for r in (answer.result.report.evidence if answer.result.report else [])}


def _claim_code(campaign_id: str, question_id: str, claim: Claim) -> str:
    """Conditions that share a draft share the code, so the same claim is rated once."""
    return "c" + short_hash("claim", campaign_id, question_id, claim.text, claim.evidence_ids)[:10]


def _claim_items(
    store: CampaignStore, answers: dict[Key, StoredAnswer], key: BlindKey, per_condition: int, sources: Sources
) -> tuple[list[dict[str, object]], dict[str, str]]:
    """Cited claims, an equal random number from every condition, and the crops of the figures and tables they cite.

    As many again come from the claims that a verifier rejected. They are rare, and their share is known anyway.
    """
    campaign_id, drafts = store.campaign().campaign_id, store.drafts()
    claims: dict[str, Claim] = {}
    where: dict[str, list[tuple[str, str, str]]] = {}
    groups: dict[str, list[str]] = {}
    for (experiment_id, question_id), answer in sorted(answers.items()):
        verdicts = first_verdicts(answer)
        for claim in rated_claims(answer):
            if not claim.evidence_ids:
                continue
            code = _claim_code(campaign_id, question_id, claim)
            claims[code] = claim
            where.setdefault(code, []).append((experiment_id, question_id, claim.claim_id))
            groups.setdefault(experiment_id, []).append(code)
            if verdicts.get(claim.claim_id) in REJECTED:
                groups.setdefault(f"{experiment_id} rejected", []).append(code)
    chosen: dict[str, None] = {}
    for name, codes in sorted(groups.items()):
        codes = sorted(set(codes))
        chosen |= dict.fromkeys(random.Random(f"{campaign_id}:{name}").sample(codes, min(per_condition, len(codes))))

    items, images = [], {}
    for code in chosen:
        claim, places = claims[code], where[code]
        known: dict[str, EvidenceRecord] = {}
        for experiment_id, question_id, _ in places:
            known |= evidence_of(answers[experiment_id, question_id], drafts.get(question_id))
        records = [known.get(i) or sources.record(i) for i in claim.evidence_ids]
        if None in records:
            continue  # without its sources the claim cannot be judged
        shown = []
        for record in filter(None, records):
            element_id = record.locator.element_id
            visual = record.kind is not EvidenceKind.TEXT
            if visual and element_id not in images and (crop := sources.image(element_id)):
                images[element_id] = crop
            shown.append(
                {
                    "where": f"{record.paper_id}, page {record.locator.page}"
                    + (f", {record.locator.label}" if record.locator.label else ""),
                    "quote": record.quote,
                    "reading": record.interpretation.description if record.interpretation else None,
                    "image": element_id if element_id in images else None,
                }
            )
        key.claims[code] = places
        items.append({"code": code, "claim": claim.text, "sources": shown})
    random.Random(f"{campaign_id}:claims").shuffle(items)
    return items, images


def export_sheet(
    store: CampaignStore,
    questions: Sequence[BenchmarkQuestion],
    sources: Sources,
    claims_per_condition: int = 20,
    only: set[str] | None = None,
    name: str = "rating-sheet",
    again: bool = False,
) -> tuple[Path, int, int]:
    """Returns the file, the number of answers and the number of claims in it.

    ``again`` makes the sheet on which the same person rates a fixed random part once more.
    """
    campaign, answers, key = store.campaign(), store.answers(), load_key(store)
    chosen = [q for q in questions if only is None or q.question_id in only]
    if again:
        by_id = {q.question_id: q for q in chosen}
        read = {k[1] for k, a in answers.items() if k[1] in by_id and rule_correctness(a, by_id[k[1]]) is None}
        chosen = [q for q in chosen if q.question_id in read]
        chosen = random.Random(f"{campaign.campaign_id}:again").sample(chosen, min(REPEATED_QUESTIONS, len(chosen)))
        claims_per_condition = 0
    answer_items = _answer_items(campaign.campaign_id, chosen, answers, key)
    claim_items, images = _claim_items(store, answers, key, claims_per_condition, sources)
    data = {
        "campaign_id": campaign.campaign_id,
        "sheet": name,
        "rater_suffix": AGAIN if again else "",
        "notice": STAND_IN_NOTICE if campaign.stand_in else "",
        "questions": answer_items,
        "claims": claim_items,
        "images": images,
    }
    # '<' is escaped so that text from a paper or a model can never close the script element.
    payload = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    path = store.directory / "ratings" / f"{name}.html"
    write_atomically(path, _TEMPLATE.read_text(encoding="utf-8").replace("/*DATA*/null", payload, 1))
    write_atomically(_key_path(store), key.model_dump_json(indent=1))
    return path, sum(len(item["answers"]) for item in answer_items), len(claim_items)  # type: ignore[arg-type]


def import_ratings(store: CampaignStore, file: Path) -> RatingFile:
    ratings = RatingFile.model_validate_json(file.read_text(encoding="utf-8-sig"))
    if ratings.campaign_id != store.campaign().campaign_id:
        raise CampaignError(f"These ratings belong to the campaign '{ratings.campaign_id}'.")
    if not ratings.rater.strip():
        raise CampaignError("The rater's name is missing. Enter it on the rating page and save again.")
    key = load_key(store)
    unknown = [a.blind_code for a in ratings.answers if a.blind_code not in key.answers]
    unknown += [c.blind_code for c in ratings.claims if c.blind_code not in key.claims]
    if unknown:
        raise CampaignError(f"{len(unknown)} ratings do not belong to any exported answer, such as {unknown[0]}.")
    target = store.directory / "ratings" / f"{utc_now():%Y%m%dT%H%M%S%f}-{short_hash(ratings.rater)[:6]}.json"
    write_atomically(target, ratings.model_dump_json(indent=1))
    return ratings


class Ratings:
    """All imported ratings. The first rater to be imported is the main one; the others measure agreement."""

    def __init__(self, store: CampaignStore, questions: Sequence[BenchmarkQuestion]) -> None:
        key = load_key(store)
        answers = store.answers()
        by_id = {q.question_id: q for q in questions}
        files = [
            RatingFile.model_validate_json(p.read_text(encoding="utf-8"))
            for p in sorted((store.directory / "ratings").glob("2*.json"))
        ]
        self.raters = list(dict.fromkeys(f.rater for f in files))
        self._answers: dict[str, dict[Key, HumanRating]] = {rater: {} for rater in self.raters}
        self._claims: dict[str, dict[tuple[str, str, str], VerdictLabel]] = {rater: {} for rater in self.raters}
        campaign_id = store.campaign().campaign_id
        for file in files:  # a later file of the same rater replaces earlier ratings
            for rating in file.answers:
                for experiment_id, question_id in key.answers.get(rating.blind_code, []):
                    answer, question = answers.get((experiment_id, question_id)), by_id.get(question_id)
                    # Skip ratings of an answer that was replaced, or of a question whose key was corrected.
                    if answer is None or question is None or answer.result.report is None:
                        continue
                    if _answer_code(campaign_id, question, answer_text(answer.result.report)) == rating.blind_code:
                        self._answers[file.rater][experiment_id, question_id] = rating
            for claim in file.claims:
                for where in key.claims.get(claim.blind_code, []):
                    if self._claim_is_current(answers.get(where[:2]), where, claim.blind_code, campaign_id):
                        self._claims[file.rater][where] = claim.label

    @staticmethod
    def _claim_is_current(
        answer: StoredAnswer | None, where: tuple[str, str, str], code: str, campaign_id: str
    ) -> bool:
        claim = next((c for c in rated_claims(answer) if c.claim_id == where[2]), None) if answer else None
        return claim is not None and _claim_code(campaign_id, where[1], claim) == code

    @property
    def main(self) -> dict[Key, HumanRating]:
        return self._answers[self.raters[0]] if self.raters else {}

    @property
    def main_claims(self) -> dict[tuple[str, str, str], VerdictLabel]:
        return self._claims[self.raters[0]] if self.raters else {}

    def second_opinions(self) -> dict[str, list[tuple[float, float]]]:
        """For each further rater, (main, other) correctness for the answers both rated, counting equal texts once."""
        pairs = {}
        for rater in self.raters[1:]:
            other = self._answers[rater]
            both = {
                self.main[k].blind_code: (self.main[k].correctness, other[k].correctness)
                for k in self.main
                if k in other
            }
            pairs[rater] = list(both.values())
        return pairs
