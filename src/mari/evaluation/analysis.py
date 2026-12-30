"""From stored answers to tables: estimates, paired differences, agreement checks and the written report."""

from __future__ import annotations

import csv
import io
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field

from ..contracts.api import ExperimentOverview, ExperimentSummary, MetricEstimate, PairedDifference
from ..contracts.benchmark import BenchmarkQuestion, QuestionType, ReviewStatus, Split
from ..contracts.experiment import ExperimentConfig, draft_pairs
from ..contracts.report import Claim, VerdictLabel
from ..providers.pricing import PriceTable
from .failures import Failure, find_failures
from .judge import Judgement, judgement_basis, load_judgements
from .matching import Sources
from .metrics import METRICS, Area, measure, rests_on_reading
from .ragas_scores import load_scores
from .rating import AGAIN, Ratings, evidence_of, first_verdicts, rated_claims
from .records import STAND_IN_NOTICE, Campaign, CampaignStore, StoredAnswer, StoredDraft, write_atomically
from .runner import is_current
from .stats import Difference, Interval, agreement, holm, mean_interval, paired_difference
from .verifier_check import VerifierErrors, VerifierRun, count_errors, load_verifier_runs

Key = tuple[str, str]
VISUAL = "figure_and_table"
#: Shown in the interface. The report has all measures.
OVERVIEW_METRICS = (
    "correctness", "judge_correctness", "completeness", "gold_shown", "recall_10", "ndcg_10", "unsupported_rate",
    "citation_precision", "location_accuracy", "correct_refusal", "wrong_refusal", "latency_s", "tokens",
    "standard_cost_usd",
)  # fmt: skip


@dataclass(frozen=True)
class Changes:
    """Questions on which a condition did better or worse than the one it is compared with."""

    better: int
    worse: int
    same: int
    newly_refused: int  # right or partly right before, declined now


@dataclass
class Analysis:
    campaign: Campaign
    questions: dict[str, BenchmarkQuestion]
    answers: dict[Key, StoredAnswer]
    scores: dict[Key, dict[str, float]]
    failures: list[Failure]
    ratings: Ratings
    judgements: dict[Key, Judgement]
    verifier_runs: dict[Key, VerifierRun]
    drafts: dict[str, StoredDraft]
    warnings: list[str] = field(default_factory=list)

    @property
    def main_metric(self) -> str:
        """Human correctness once anything has been rated by a person; the judge's until then."""
        return "correctness" if self.ratings.main else "judge_correctness"

    def config(self, experiment_id: str) -> ExperimentConfig:
        return next(c for c in self.campaign.experiments if c.experiment_id == experiment_id)

    def pairs(self) -> list[tuple[str, str]]:
        """Each condition with the one it is compared with, if both are in this campaign."""
        present = {c.experiment_id for c in self.campaign.experiments}
        return [(c.experiment_id, o) for c in self.campaign.experiments for o in c.comparisons if o in present]

    def groups(self) -> list[str]:
        return ["all", *(t.value for t in QuestionType), VISUAL]

    def _in_group(self, question_id: str, group: str) -> bool:
        kind = self.questions[question_id].type
        if group == VISUAL:
            return kind in (QuestionType.FIGURE, QuestionType.TABLE)
        return group == "all" or kind.value == group

    def values(self, experiment_id: str, metric: str, group: str = "all") -> dict[str, float]:
        return {
            question_id: scores[metric]
            for (experiment, question_id), scores in self.scores.items()
            if experiment == experiment_id and metric in scores and self._in_group(question_id, group)
        }

    def estimate(self, experiment_id: str, metric: str, group: str = "all") -> Interval | None:
        return mean_interval(list(self.values(experiment_id, metric, group).values()), self.campaign.seed)

    def difference(self, new: str, old: str, metric: str, group: str = "all") -> Difference | None:
        """Only questions that both conditions answered with the same model version."""
        comparable = self._comparable(new, old)
        a, b = self.values(new, metric, group), self.values(old, metric, group)
        return paired_difference(
            {q: v for q, v in a.items() if q in comparable}, {q: v for q, v in b.items() if q in comparable},
            self.campaign.seed,
        )  # fmt: skip

    def _comparable(self, new: str, old: str) -> set[str]:
        shares = draft_pairs(self.campaign.experiments).get(new) == old
        return {
            q
            for q in self.questions
            if (a := self.answers.get((new, q)))
            and (b := self.answers.get((old, q)))
            and a.model_version.name == b.model_version.name
            and (not shares or a.result.shared_draft_id == b.result.shared_draft_id)
        }

    def version_mismatches(self) -> int:
        """Pairs left out of a comparison because the model changed between their two answers."""
        both = [
            (new, old, q)
            for new, old in self.pairs()
            for q in self.questions
            if (new, q) in self.answers and (old, q) in self.answers
        ]
        return sum(self.answers[n, q].model_version.name != self.answers[o, q].model_version.name for n, o, q in both)

    def changes(self, new: str, old: str) -> Changes:
        comparable = self._comparable(new, old)
        a, b = self.values(new, self.main_metric), self.values(old, self.main_metric)
        shared = [q for q in a if q in b and q in comparable]
        refused = [q for q in shared if self.scores[new, q].get("wrong_refusal") == 1 and b[q] > 0]
        return Changes(
            better=sum(a[q] > b[q] for q in shared),
            worse=sum(a[q] < b[q] for q in shared),
            same=sum(a[q] == b[q] for q in shared),
            newly_refused=len(refused),
        )

    # --- Can the automatic checks be trusted? ---

    def judge_vs_human(self) -> list[tuple[float, float]]:
        """(human, judge) correctness, counting identical answers once."""
        pairs = {}
        for key, rating in self.ratings.main.items():
            judgement = self.judgements.get(key)
            if judgement and judgement.grade:
                pairs[rating.blind_code] = (rating.correctness, judgement.grade.correctness.score)
        return list(pairs.values())

    def claims_vs_human(self, source: str) -> list[tuple[bool, bool]]:
        """(human, automatic) 'is fully supported', from the judge or from the system's own ``verifier``."""
        pairs = {}
        for where, human in self.ratings.main_claims.items():
            label = self._judged(where) if source == "judge" else self._verified(where)
            if label:  # a claim in a shared draft was rated once and counts once
                pairs[self._identity(where)] = (human is VerdictLabel.SUPPORTED, label is VerdictLabel.SUPPORTED)
        return list(pairs.values())

    def _identity(self, where: tuple[str, str, str]) -> tuple[str, ...]:
        claim = self.rated_claim(where)
        return (where[1], claim.text, *claim.evidence_ids) if claim else where

    def _judged(self, where: tuple[str, str, str]) -> VerdictLabel | None:
        """The judge reads reports, a person may have rated the first draft: only an unchanged claim can be compared."""
        key, claim = where[:2], self.rated_claim(where)
        report, judgement = self.answers[key].result.report, self.judgements.get(key)
        if claim is None or report is None or judgement is None:
            return None
        same = {c.claim_id for c in report.claims if (c.text, c.evidence_ids) == (claim.text, claim.evidence_ids)}
        return next((c.label for c in judgement.claims or [] if c.claim_id in same), None)

    def _verified(self, where: tuple[str, str, str]) -> VerdictLabel | None:
        answer, run = self.answers[where[:2]], self.verifier_runs.get(where[:2])
        if answer.result.first_verification:
            return first_verdicts(answer).get(where[2])
        if run and run.run_id == answer.result.run_id:
            return next((v.label for v in run.verdicts if v.claim_id == where[2]), None)
        return None

    def rated_claim(self, where: tuple[str, str, str]) -> Claim | None:
        return next((c for c in rated_claims(self.answers[where[:2]]) if c.claim_id == where[2]), None)

    def verifier_errors(self) -> dict[str, VerifierErrors]:
        """In real use (conditions that verify), and on the claims of the others."""
        groups: dict[str, list[tuple[VerdictLabel, VerdictLabel]]] = {}
        for where, human in self.ratings.main_claims.items():
            if verdict := self._verified(where):
                checked = self.answers[where[:2]].result.first_verification is not None
                name = where[0] if checked else "Claims from other setups"
                groups.setdefault(name, []).append((human, verdict))
        return {name: count_errors(pairs) for name, pairs in sorted(groups.items())}

    def human_support(self) -> dict[str, Counter[VerdictLabel]]:
        """What a person said about rated claims, by what they rest on. Each claim counts once."""
        text, reading = Counter[VerdictLabel](), Counter[VerdictLabel]()
        seen = set()
        for where, human in self.ratings.main_claims.items():
            claim = self.rated_claim(where)
            if claim is None or self._identity(where) in seen:
                continue
            seen.add(self._identity(where))
            evidence = evidence_of(self.answers[where[:2]], self.drafts.get(where[1]))
            (reading if rests_on_reading(claim, evidence.values()) else text)[human] += 1
        return {"printed text": text, "a reading from an image": reading}


def analyse(
    store: CampaignStore, questions: Sequence[BenchmarkQuestion], sources: Sources, prices: PriceTable
) -> Analysis:
    campaign = store.campaign()
    by_id = {q.question_id: q for q in questions if q.question_id in campaign.question_ids}
    configs = {c.experiment_id: c for c in campaign.experiments}
    stored = store.answers()
    answers = {k: a for k, a in stored.items() if k[1] in by_id and is_current(a, by_id[k[1]], configs[k[0]])}
    judgements = {
        key: judgement
        for key, judgement in load_judgements(store).items()
        if key in answers
        and answers[key].result.report
        and judgement.basis == judgement_basis(answers[key], by_id[key[1]], judgement.judge_model)
    }
    ratings = Ratings(store, questions)
    scores = {
        key: measure(
            answer,
            by_id[key[1]],
            configs[key[0]].factors,
            sources,
            prices,
            judgements.get(key),
            ratings.main.get(key),
        )
        for key, answer in answers.items()
    }
    for key, extra in load_scores(store).items():
        if key in scores and extra.run_id == answers[key].result.run_id:
            values = {"ragas_faithfulness": extra.faithfulness, "ragas_context_recall": extra.context_recall}
            scores[key] |= {name: value for name, value in values.items() if value is not None}
    _drop_unfinished_ratings(scores, [c.experiment_id for c in campaign.experiments], bool(ratings.main))
    result = Analysis(
        campaign, by_id, answers, scores, [], ratings, judgements, load_verifier_runs(store), store.drafts()
    )
    result.failures = find_failures(result.answers, by_id, configs, scores, sources, result.main_metric)
    result.warnings = _warnings(result, len(stored) - len(answers))
    return result


def _drop_unfinished_ratings(scores: dict[Key, dict[str, float]], experiments: list[str], any_rated: bool) -> None:
    """Human scores count for a question only when all its answers have one.

    Refusals and failures are scored by rule at once. Averaging them with the few answers rated so far would make every
    condition look worse, and the conditions that refuse more often worst of all.
    """
    for question in {question for _, question in scores}:
        rows = [scores.get((e, question)) for e in experiments]
        if not any_rated or any(row is not None and "correctness" not in row for row in rows):
            for row in filter(None, rows):
                row.pop("correctness", None)
                row.pop("completeness", None)


def _warnings(a: Analysis, outdated: int) -> list[str]:
    notes = []
    if a.campaign.split is Split.DEV:
        notes.append(
            "These are the development questions, which prompts and settings were tuned on. Not a test result."
        )
    drafts = sum(q.review is not ReviewStatus.APPROVED for q in a.questions.values())
    if drafts:
        notes.append(f"{drafts} of {len(a.questions)} questions have not been checked by a person.")
    expected = len(a.questions) * len(a.campaign.experiments)
    if missing := expected - len(a.answers):
        notes.append(f"{missing} of {expected} answers are missing, so the averages may still change.")
    if outdated:
        notes.append(f"{outdated} stored answers are left out: their question or configuration has changed since.")
    if mismatched := a.version_mismatches():
        notes.append(
            f"The model was updated during the runs. {mismatched} pairs are left out of the comparisons. "
            "Repeat them with 'run --repeat-outdated'."
        )
    limits = {"budget_refused": "the budget refused a step", "vision_failed": "no figure could be read"}
    for name, what in limits.items():
        counts = {c.experiment_id: sum(a.values(c.experiment_id, name).values()) for c in a.campaign.experiments}
        if cut := [f"{e} {n:.0f}" for e, n in counts.items() if n]:
            notes.append(f"Runs in which {what}: {', '.join(cut)}. There the condition was not fully what it says.")
    unrated = {q for (_, q), s in a.scores.items() if "correctness" not in s}
    if not a.ratings.main:
        notes.append("No person has rated the answers yet. Correctness by the judge is provisional.")
    elif unrated:
        notes.append(f"{len(unrated)} questions are not fully rated yet. Human scores leave them out.")
    failed = sum(j.error is not None for j in a.judgements.values())
    if failed:
        notes.append(f"The judge failed on {failed} answers. Run 'judge' again.")
    unjudged = [k for k, s in a.scores.items() if "judge_correctness" not in s]
    if unjudged:
        notes.append(f"{len(unjudged)} answers have not been graded by the judge.")
    if a.judgements and not a.ratings.main_claims:
        notes.append("The automatic claim checks have not been compared with human labels, so do not rely on them yet.")
    if a.ratings.main_claims and not a.claims_vs_human("verifier"):
        notes.append("The system's own verifier has not been tested on the rated claims. Run 'check-verifier'.")
    if len({j.judge_model for j in a.judgements.values()}) > 1:
        notes.append("Answers were graded by different judge models. Run 'judge' again so that all use the same one.")
    return notes


# --- Output ----------------------------------------------------------------------------------------------------------


def number(value: float, metric: str) -> str:
    m = METRICS[metric]
    if m.percent:
        return f"{100 * value:.1f}%"
    if metric.endswith("_usd"):
        return f"${value:.4f}"
    return f"{value:,.0f}" if abs(value) >= 1000 else f"{value:.2f}"


def _signed(value: float, metric: str) -> str:
    text = number(abs(value), metric).replace("%", " pts")
    return text if value == 0 else f"{'+' if value > 0 else '-'}{text}"


def _table(header: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    def line(cells: Sequence[object]) -> str:
        return "| " + " | ".join(str(c).replace("|", "\\|").replace("\n", " ") for c in cells) + " |"

    return "\n".join([line(header), "|" + "---|" * len(header), *(line(row) for row in rows)])


def _comparison_rows(a: Analysis, metric: str) -> list[list[str]]:
    found = {(new, old): d for new, old in a.pairs() if (d := a.difference(new, old, metric))}
    adjusted = holm({f"{new}-{old}": d.p_value for (new, old), d in found.items()})
    rows = []
    for (new, old), d in found.items():
        interval = f"{_signed(d.low, metric)} to {_signed(d.high, metric)}"
        p = adjusted[f"{new}-{old}"]
        clear = "no clear difference"
        if not d.low <= 0 <= d.high:
            clear = ("higher" if d.value > 0 else "lower") + ("" if p < 0.05 else ", but not after correction")
        whole = " (whole system)" if a.config(new).whole_system_against == old else ""
        rows.append(
            [
                f"{new} vs {old}{whole}",
                d.n,
                _signed(d.value, metric),
                interval,
                "<0.001" if p < 0.001 else f"{p:.3f}",
                clear,
            ]
        )
    return rows


def _agreement_line(name: str, pairs: list[tuple[float, float]] | list[tuple[bool, bool]]) -> list[str]:
    if not pairs:
        return [name, "0", "not rated yet", ""]
    same, kappa = agreement([(float(x), float(y)) for x, y in pairs])
    return [name, str(len(pairs)), f"{100 * same:.0f}%", "not defined" if kappa is None else f"{kappa:.2f}"]


def render_report(a: Analysis) -> str:
    c = a.campaign
    ids = [e.experiment_id for e in c.experiments]
    parts = [f"# Experiment report: {c.campaign_id}"]
    if c.stand_in:
        parts.append(f"> **{STAND_IN_NOTICE}**")
    versions = Counter(x.model_version.name for x in a.answers.values())
    dates = sorted(x.result.finished_at for x in a.answers.values())
    models = sorted({x.result.manifest.llm for x in a.answers.values()})
    judges = sorted({j.judge_model for j in a.judgements.values()})
    period = f"{dates[0]:%Y-%m-%d} to {dates[-1]:%Y-%m-%d} (UTC)" if dates else "no answers yet"
    parts.append(
        _table(
            ["Setting", "Value"],
            [
                ["Questions", f"{len(a.questions)} ({c.split.value})"],
                ["Benchmark file (SHA-256)", c.benchmark_sha256[:16]],
                ["Model", ", ".join(models)],
                ["Listed model version", ", ".join(f"{v} ({n} answers)" for v, n in versions.items())],
                ["Run dates", period],
                ["Judge", ", ".join(judges) or "not run"],
                ["Raters", len(a.ratings.raters) or "none yet"],
                ["Questions at the same time", c.parallel],
            ],
        )
    )
    if a.warnings:
        parts.append("## Read this first\n\n" + "\n".join(f"- {w}" for w in a.warnings))

    main = a.main_metric
    parts.append(
        f"## Main comparison: {METRICS[main].label}\n\n"
        "Each row compares two conditions on the same questions. They differ in one part, except in the row of the "
        "whole system against text RAG, which cannot say which part made the difference. The interval is a 95% "
        "paired bootstrap interval. p is from a sign-flip test, corrected for the number of rows (Holm). 'No clear "
        "difference' means that the data cannot tell, not that the two are equal.\n\n"
        + _table(["Comparison", "n", "Difference", "95% interval", "p (Holm)", "Reading"], _comparison_rows(a, main))
    )
    change_rows = [
        [f"{new} vs {old}", x.better, x.worse, x.same, x.newly_refused]
        for new, old in a.pairs()
        for x in [a.changes(new, old)]
    ]
    parts.append(
        "Questions that changed. 'Newly refused' were at least partly right before and are declined now.\n\n"
        + _table(["Comparison", "Better", "Worse", "Same", "Newly refused"], change_rows)
    )

    parts.append("## All measures\n\nMean over questions, with the number of questions when it is not all of them.")
    for area in Area:
        rows = []
        for m in (m for m in METRICS.values() if m.area is area):
            cells = []
            for e in ids:
                x = a.estimate(e, m.name)
                cells.append(
                    "" if x is None else number(x.value, m.name) + (f" (n={x.n})" if x.n < len(a.questions) else "")
                )
            if any(cells):
                rows.append([m.label + (" *" if m.by_model else ""), *cells])
        if rows:
            parts.append(f"### {area.value}\n\n" + _table(["Measure", *ids], rows))
    parts.append(
        "\\* Labelled by the judge model. An empty cell means that the measure does not apply. E0 cites nothing, so it "
        "has no retrieval, grounding or citation scores.\n\n"
        + "\n".join(f"- {m.label}: {m.meaning}." for m in METRICS.values() if m.meaning)
    )

    rows = []
    for group in a.groups()[1:]:
        cells = [a.estimate(e, main, group) for e in ids]
        if any(cells):
            n = max(x.n for x in cells if x)
            rows.append([group.replace("_", " "), n, *("" if x is None else number(x.value, main) for x in cells)])
    parts.append(
        f"## {METRICS[main].label} by question type\n\nOnly 10 to 20 questions per type: descriptive, not a test.\n\n"
        + _table(["Type", "n", *ids], rows)
    )

    if ("S1", "E6") in a.pairs():
        rows = []
        for name in (
            main,
            "gold_shown",
            "searches",
            "completed",
            "tool_use",
            "recovery",
            "latency_s",
            "llm_calls",
            "tokens",
            "standard_cost_usd",
        ):
            many, one, d = a.estimate("E6", name), a.estimate("S1", name), a.difference("S1", "E6", name)
            if many and one and d:
                interval = f"{_signed(d.low, name)} to {_signed(d.high, name)}"
                rows.append([METRICS[name].label, number(many.value, name), number(one.value, name), interval])
        parts.append(
            "## Five agents (E6) or one (S1)\n\nBoth have the same model, tools, questions and budget limits.\n\n"
            + _table(["Measure", "E6", "S1", "95% interval of S1 minus E6"], rows)
        )

    trust = [
        _agreement_line("Judge, correctness of answers", a.judge_vs_human()),
        _agreement_line("Judge, claim fully supported", a.claims_vs_human("judge")),
        _agreement_line("System's own verifier, claim fully supported", a.claims_vs_human("verifier")),
    ]
    trust += [
        _agreement_line("Main rater, second time" if name.endswith(AGAIN) else f"Rater {i}, correctness", p)
        for i, (name, p) in enumerate(a.ratings.second_opinions().items(), 2)
    ]
    parts.append(
        "## How far the automatic checks can be trusted\n\nEach is compared with the main human rater. Kappa removes "
        "agreement that would happen by chance: 0 is chance, 1 is perfect.\n\n"
        + _table(["Compared", "Items", "Same label", "Kappa (weighted)"], trust)
    )

    support = [
        [name, sum(c.values()), *(c[label] for label in VerdictLabel)] for name, c in a.human_support().items() if c
    ]
    if support:
        parts.append(
            "Claims rated by the main rater, by what they cite. The rater sees the image, the judge sees only what the "
            "vision model said about it.\n\n" + _table(["Claims that cite", "Rated", *VerdictLabel], support)
        )
    if errors := a.verifier_errors():
        parts.append(
            "### Mistakes of the system's own verifier\n\nCounts among the rated claims. Rejected claims are rated "
            "more often than their share, so do not add the two halves into one error rate.\n\n"
            + _table(
                ["Claims of", "Kept, rated", "of these not supported", "Rejected, rated", "of these fully supported"],
                [[name, e.kept, e.kept_wrong, e.rejected, e.rejected_right] for name, e in errors.items()],
            )
        )

    causes = list(dict.fromkeys(f.cause for f in a.failures))
    counts = Counter((f.experiment_id, f.cause) for f in a.failures)
    rows = [[cause.label, *(counts[e, cause] or "" for e in ids)] for cause in sorted(causes, key=lambda x: x.order)]
    parts.append(
        "## Failures\n\nAnswers that were not fully correct, by the first step that went wrong. The program assigns "
        "the cause from what was retrieved and cited. Read the cases in failures.csv before drawing conclusions.\n\n"
        + (_table(["Cause", *ids], rows) if rows else "None, or not graded yet.")
    )
    return "\n\n".join(parts) + "\n"


def _csv(header: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(header)
    writer.writerows([[_cell(value) for value in row] for row in rows])
    return "\ufeff" + out.getvalue()  # the mark makes Excel read UTF-8


def _cell(value: object) -> object:
    """Text from a model or a paper must not run as a spreadsheet formula."""
    return f"'{value}" if isinstance(value, str) and value[:1] in "=+-@\t\r" and value[:1] else value


def write_outputs(store: CampaignStore, a: Analysis) -> list[str]:
    """Write everything to the campaign's ``report`` folder and return the file names."""
    ids = [e.experiment_id for e in a.campaign.experiments]
    folder, kind = store.directory / "report", "STAND-IN" if a.campaign.stand_in else "real"
    estimates = [
        [kind, e, m, g, x.n, x.value, x.low, x.high]
        for e in ids for m in METRICS for g in a.groups() if (x := a.estimate(e, m, g))
    ]  # fmt: skip
    differences = [
        [kind, new, old, m, g, d.n, d.value, d.low, d.high, d.p_value]
        for new, old in a.pairs() for m in METRICS for g in ("all", VISUAL, "multi_hop", "cross_paper")
        if (d := a.difference(new, old, m, g))
    ]  # fmt: skip
    per_question = [
        [kind, e, q, a.questions[q].type.value, a.answers[e, q].model_version.name, *(s.get(m, "") for m in METRICS)]
        for (e, q), s in sorted(a.scores.items())
    ]
    failures = [
        [kind, f.experiment_id, f.question_id, f.question_type, f.score, f.cause.label, f.detail, f.question,
         f.expected, f.answer, ""]
        for f in a.failures
    ]  # fmt: skip
    files = {
        "report.md": render_report(a),
        "estimates.csv": _csv(["data", "condition", "metric", "group", "n", "mean", "ci_low", "ci_high"], estimates),
        "differences.csv": _csv(
            ["data", "condition", "baseline", "metric", "group", "n", "difference", "ci_low", "ci_high", "p"],
            differences,
        ),
        "per-question.csv": _csv(["data", "condition", "question", "type", "model_version", *METRICS], per_question),
        "failures.csv": _csv(
            ["data", "condition", "question_id", "type", "score", "cause", "detail", "question", "expected", "answer",
             "cause after reading"], failures,
        ),
    }  # fmt: skip
    if not a.campaign.stand_in:  # the interface shows this file, and its format has no place for the notice
        files["overview.json"] = overview(a).model_dump_json(indent=1)
    for name, text in files.items():
        write_atomically(folder / name, text)
    return list(files)


def overview(a: Analysis) -> ExperimentOverview:
    """The part of the results that the web interface shows."""
    shown = [m for m in OVERVIEW_METRICS if m != ("judge_correctness" if a.ratings.main else "correctness")]
    done = Counter(e for e, _ in a.answers)
    return ExperimentOverview(
        experiments=[
            ExperimentSummary(
                experiment_id=e.experiment_id,
                name=e.name,
                tests=e.tests,
                compare_with=e.compare_with,
                questions_done=done[e.experiment_id],
                metrics=[
                    MetricEstimate(metric=m, group=g, n=x.n, value=x.value, ci_low=x.low, ci_high=x.high)
                    for m in shown
                    for g in a.groups()
                    if (x := a.estimate(e.experiment_id, m, g))
                ],
            )
            for e in a.campaign.experiments
        ],
        differences=[
            PairedDifference(
                metric=m, experiment_id=new, baseline_id=old, n=d.n, difference=d.value, ci_low=d.low, ci_high=d.high
            )
            for m in shown
            for new, old in a.pairs()
            if (d := a.difference(new, old, m))
        ],
    )
