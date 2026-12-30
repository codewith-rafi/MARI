"""Judge, blind rating, failure causes and the report."""

from __future__ import annotations

import json
from collections import Counter

import pytest
from eval_helpers import (
    CONFIGS,
    make_answer,
    make_evidence,
    make_question,
    make_questions,
    make_refusal,
    make_report,
    make_store,
)

from mari.agents.evidence_pack import EvidencePack
from mari.agents.report import build_report
from mari.config import PROJECT_ROOT
from mari.contracts.agents import DraftReport, VerificationResult
from mari.contracts.base import utc_now
from mari.contracts.benchmark import QuestionType
from mari.contracts.evidence import EvidenceKind, VisualInterpretation
from mari.contracts.report import (
    CellState,
    CheckResult,
    Claim,
    ClaimKind,
    ClaimVerdict,
    ComparisonCell,
    ComparisonRow,
    ComparisonTable,
    VerificationCheck,
)
from mari.contracts.trace import RunError
from mari.evaluation.analysis import analyse, render_report, write_outputs
from mari.evaluation.failures import Cause, find_cause
from mari.evaluation.judge import Judge, answer_text, judge_all, load_judgements, to_judge
from mari.evaluation.rating import AGAIN, Ratings, export_sheet, import_ratings, load_key
from mari.evaluation.records import STAND_IN_NOTICE, CampaignError
from mari.evaluation.standin import NAME, StandInCorpus, stand_in_judge_model
from mari.evaluation.verifier_check import VerifierErrors, check_verifier
from mari.providers.llm import LLMError, ScriptedModel
from mari.providers.pricing import PriceTable

PRICES = PriceTable.load(PROJECT_ROOT / "configs" / "pricing.yaml")
RIGHT, WRONG = "It reached the stated accuracy.", "Stand-in answer that is wrong."


def _fill(store, questions, texts):
    """texts: experiment -> answer text. Returns the corpus."""
    corpus = StandInCorpus(questions)
    for question in questions:
        items = corpus.gold.get(question.question_id, corpus.distractors[:1])
        for experiment, text in texts.items():
            report = (
                make_refusal(question)
                if question.should_abstain
                else make_report(question, text, [corpus.evidence(i) for i in items])
            )
            store.save_answer(make_answer(question, experiment, report, tuple(items)))
    return corpus


# --- Judge ---


async def test_the_judge_grades_what_rules_cannot_and_only_once(tmp_path):
    questions = make_questions(texts=2)
    store = make_store(tmp_path, questions, ("E1", "E2"))
    _fill(store, questions, {"E1": RIGHT, "E2": WRONG})
    todo = to_judge(store, questions, NAME)
    assert len(todo) == 4  # not the refusals
    assert await judge_all(store, todo, Judge(stand_in_judge_model(), stand_in=True)) is None
    found = load_judgements(store)
    assert found["E1", questions[0].question_id].grade.correctness == "correct"
    assert found["E2", questions[0].question_id].grade.correctness == "wrong"
    assert to_judge(store, questions, NAME) == []
    assert len(to_judge(store, questions, "another-judge")) == 4
    questions[0] = questions[0].model_copy(update={"rubric": ["Corrected"]})
    assert len(to_judge(store, questions, NAME)) == 2


async def test_the_judge_does_not_see_the_condition(tmp_path):
    question = make_question()
    seen = []
    real = stand_in_judge_model()

    def spy(request):
        seen.append(request.system + request.user)
        return real._reply(request) if hasattr(real, "_reply") else None

    model = ScriptedModel(spy)
    model.name = NAME
    evidence = [make_evidence("PMC1", 2, "Model 1 reached 0.01.")]
    answer = make_answer(question, "E6", make_report(question, RIGHT, evidence))
    await Judge(model, stand_in=True).judge(answer, question)
    assert seen
    assert not any("E6" in text or answer.result.run_id in text for text in seen)


async def test_incomplete_and_failed_judgements(tmp_path):
    question = make_question()
    evidence = [make_evidence("PMC1", 2, "Model 1 reached 0.01.")]
    answer = make_answer(question, report=make_report(question, RIGHT, evidence))

    def partial(request):
        if request.prompt_name == "grade_answer":
            return {"rubric": [{"number": 1, "met": True}], "conflicts": [], "correctness": "correct", "reason": "x"}
        return {
            "claims": [
                {"claim_id": "cl-001", "label": "supported", "supporting_ids": ["ev-made-up"], "stated_anywhere": True}
            ]
        }

    judgement = await Judge(ScriptedModel(partial)).judge(answer, question)
    assert judgement.grade is None and "incomplete_grade" in judgement.error
    assert judgement.claims[0].supporting_ids == []  # an id that was never cited does not count

    def no_money(request):
        raise LLMError("http_402", "Insufficient balance")

    with pytest.raises(LLMError):
        await Judge(ScriptedModel(no_money)).judge(answer, question)


async def test_a_claim_without_a_citation_is_never_supported():
    question = make_question()
    evidence = [make_evidence("PMC1", 2, "Model 1 reached 0.01.")]
    report = make_report(question, RIGHT, evidence)
    report.claims.append(Claim(claim_id="cl-002", kind=ClaimKind.FACT, text="More.", evidence_ids=[]))
    report.sections[0].claim_ids.append("cl-002")

    def generous(request):
        if request.prompt_name == "grade_answer":
            rubric = [{"number": n, "met": True} for n in (1, 2)]
            return {"rubric": rubric, "conflicts": [], "correctness": "correct", "reason": "x"}
        return {
            "claims": [
                {"claim_id": c, "label": "supported", "supporting_ids": [], "stated_anywhere": True}
                for c in ("cl-001", "cl-002")
            ]
        }

    judgement = await Judge(ScriptedModel(generous)).judge(make_answer(question, report=report), question)
    assert [c.label for c in judgement.claims] == ["supported", "unsupported"]


# --- Rating ---


def _payload(path):
    text = path.read_text(encoding="utf-8").split('id="data">', 1)[1].split("</script>", 1)[0]
    return json.loads(text)


def _file(path, sheet, rater, score, claims=True, campaign="stand-in-t"):
    data = {
        "campaign_id": campaign,
        "rater": rater,
        "saved_at": utc_now().isoformat(),
        "answers": [
            {"blind_code": a["code"], "question_id": q["question_id"], "rater": rater, "completeness": 0.5,
             "correctness": score(a["text"])}
            for q in sheet["questions"] for a in q["answers"]
        ],
        "claims": [{"blind_code": c["code"], "rater": rater, "label": "supported"} for c in sheet["claims"]]
        if claims else [],
    }  # fmt: skip
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_the_sheet_is_blind_and_shows_equal_answers_once(tmp_path):
    questions = make_questions(texts=3)
    store = make_store(tmp_path, questions, ("E1", "E2", "E6"))
    _fill(store, questions, {"E1": RIGHT, "E2": RIGHT, "E6": "Other </script><b>text"})
    path, answers, claims = export_sheet(store, questions, StandInCorpus(questions), claims_per_condition=2)
    assert answers == 6
    assert claims == len({c["code"] for c in _payload(path)["claims"]}) <= 6  # E1 and E2 may both have drawn one claim
    sheet = _payload(path)
    text = json.dumps(sheet)
    assert not any(f'"{e}"' in text for e in CONFIGS)
    assert "r-E" not in text
    assert sheet["notice"] == STAND_IN_NOTICE
    assert len(sheet["questions"]) == 3  # the refusals of the unanswerable question need no reading
    assert Counter(len(keys) for keys in load_key(store).answers.values()) == {2: 3, 1: 3}


def test_ratings_come_back_to_the_right_answers(tmp_path):
    questions = make_questions(texts=3)
    store = make_store(tmp_path, questions, ("E1", "E2", "E6"))
    _fill(store, questions, {"E1": RIGHT, "E2": RIGHT, "E6": WRONG})
    sheet = _payload(export_sheet(store, questions, StandInCorpus(questions))[0])
    import_ratings(store, _file(tmp_path / "a.json", sheet, "Ann", lambda t: float(RIGHT in t)))
    import_ratings(store, _file(tmp_path / "b.json", sheet, "Bo", lambda t: 1.0, claims=False))
    ratings = Ratings(store, questions)
    assert ratings.raters == ["Ann", "Bo"]
    assert {key[0]: r.correctness for key, r in ratings.main.items()} == {"E1": 1, "E2": 1, "E6": 0}
    assert len(ratings.main_claims) == 9
    assert sorted(ratings.second_opinions()["Bo"]) == [(0, 1)] * 3 + [(1, 1)] * 3
    # A replaced answer loses its rating.
    changed = make_answer(questions[0], "E6", make_report(questions[0], "New text.", []))
    store.save_answer(changed)
    assert ("E6", questions[0].question_id) not in Ratings(store, questions).main


def test_foreign_ratings_are_refused(tmp_path):
    questions = make_questions(texts=1)
    store = make_store(tmp_path, questions, ("E1",))
    _fill(store, questions, {"E1": RIGHT})
    sheet = _payload(export_sheet(store, questions, StandInCorpus(questions))[0])
    with pytest.raises(CampaignError, match="belong to the campaign"):
        import_ratings(store, _file(tmp_path / "a.json", sheet, "Ann", lambda t: 1.0, campaign="other"))
    sheet["questions"][0]["answers"][0]["code"] = "a0000000000"
    with pytest.raises(CampaignError, match="do not belong"):
        import_ratings(store, _file(tmp_path / "b.json", sheet, "Ann", lambda t: 1.0))


# --- Failure causes ---


def test_the_first_broken_step_is_named():
    question, impossible = make_question(), make_question(9, QuestionType.UNANSWERABLE)
    figure = make_question(3, QuestionType.FIGURE)
    questions = [question, impossible, figure]
    corpus = StandInCorpus(questions)
    gold, noise = corpus.gold[question.question_id][0], corpus.distractors[0]
    right, other = corpus.evidence(gold), corpus.evidence(noise)

    def cause(q, report, ranking=(), scores=None, experiment="E2", shown=None):
        shown = [corpus.evidence(i).evidence_id for i in (ranking if shown is None else shown)]
        answer = make_answer(q, experiment, report, ranking, evidence_shown=shown)
        return find_cause(answer, q, CONFIGS[experiment], scores or {}, corpus)[0]

    assert cause(question, None) is Cause.RUN_FAILED
    assert cause(impossible, make_report(impossible, "x", [])) is Cause.ANSWERED_UNANSWERABLE
    assert cause(question, make_report(question, "x", []), experiment="E0") is Cause.NO_RETRIEVAL
    assert cause(question, make_report(question, "x", [other]), (noise,)) is Cause.NOT_RETRIEVED
    assert cause(question, make_report(question, "x", [other]), (gold,), shown=(noise,)) is Cause.NOT_SHOWN
    assert (
        cause(question, make_report(question, "x", [other]), (noise,), {"gold_cited": 0}, shown=(gold,))
        is Cause.NOT_USED
    )
    assert cause(question, make_refusal(question), (gold,)) is Cause.REFUSED_WITH_EVIDENCE
    assert cause(question, make_report(question, "x", [other]), (gold,), {"gold_cited": 0}) is Cause.NOT_USED
    assert cause(question, make_report(question, "x", [right]), (gold,), {"gold_cited": 1}) is Cause.MISINTERPRETED
    item = corpus.gold[figure.question_id][0]
    report = make_report(figure, "x", [corpus.evidence(item)])
    assert cause(figure, report, (item,), {"gold_cited": 1}) is Cause.VISUAL_MISREAD


# --- Report ---


async def _judged(store, questions):
    await judge_all(store, to_judge(store, questions, NAME), Judge(stand_in_judge_model(), stand_in=True))


async def test_the_report_finds_a_real_difference_and_says_stand_in(tmp_path):
    questions = make_questions(texts=20, unanswerable=2)
    store = make_store(tmp_path, questions, ("E1", "E2"))
    corpus = _fill(store, questions, {"E1": WRONG, "E2": RIGHT})
    await _judged(store, questions)
    result = analyse(store, questions, corpus, PRICES)
    assert result.main_metric == "judge_correctness"
    found = result.difference("E2", "E1", "judge_correctness")
    assert (found.n, round(found.value, 3)) == (22, 0.909)
    assert {f.experiment_id for f in result.failures} == {"E1"}
    text = render_report(result)
    assert STAND_IN_NOTICE in text and "No person has rated" in text
    files = write_outputs(store, result)
    assert "overview.json" not in files  # nothing that the interface could show as a result
    for name in files:
        content = (store.directory / "report" / name).read_text(encoding="utf-8-sig")
        assert "stand-in" in content.lower(), name


async def test_human_scores_wait_until_a_question_is_fully_rated(tmp_path):
    questions = make_questions(texts=3, unanswerable=1)
    store = make_store(tmp_path, questions, ("E1", "E2"))
    corpus = _fill(store, questions, {"E1": RIGHT, "E2": WRONG})
    assert "correctness" not in {m for s in analyse(store, questions, corpus, PRICES).scores.values() for m in s}
    sheet = _payload(export_sheet(store, questions, StandInCorpus(questions))[0])
    sheet["questions"][0]["answers"].pop()
    import_ratings(store, _file(tmp_path / "a.json", sheet, "Ann", lambda t: float(RIGHT in t)))
    result = analyse(store, questions, corpus, PRICES)
    assert result.main_metric == "correctness"
    assert len(result.values("E1", "correctness")) == 3  # two rated questions and the one decided by rule
    assert any("not fully rated" in w for w in result.warnings)


async def test_answers_from_different_model_versions_are_not_compared(tmp_path):
    questions = make_questions(texts=4, unanswerable=0)
    store = make_store(tmp_path, questions, ("E1", "E2"))
    corpus = _fill(store, questions, {"E1": RIGHT, "E2": RIGHT})
    store.save_answer(make_answer(questions[0], "E2", make_refusal(questions[0]), model="v2"))
    result = analyse(store, questions, corpus, PRICES)
    assert result.version_mismatches() == 1
    assert result.difference("E2", "E1", "latency_s").n == 3
    assert any("updated" in w for w in result.warnings)


def test_a_rater_sees_what_is_missing_but_not_that_a_verifier_was_at_work():
    question = make_question()
    evidence = [make_evidence("PMC1", 2, "Model 1 reached 0.01.")]
    report = make_report(question, RIGHT, evidence)
    second = Claim(claim_id="cl-002", kind=ClaimKind.FACT, text="Too much.", evidence_ids=[evidence[0].evidence_id])
    draft = DraftReport(claims=[*report.claims, second], sections=report.sections)
    verdicts = [
        ClaimVerdict(
            claim_id=claim_id,
            label=label,
            rationale="x",
            checks=[CheckResult(check=VerificationCheck.ENTAILMENT, passed=label == "supported")],
        )
        for claim_id, label in (("cl-001", "supported"), ("cl-002", "unsupported"))
    ]
    checked = build_report(question.question, draft, VerificationResult(verdicts=verdicts), EvidencePack(evidence))
    assert checked.abstention_reason
    assert answer_text(checked) == f"- {RIGHT}"
    draft = draft.model_copy(update={"abstention_reason": "The test set."})
    partial = build_report(question.question, draft, None, EvidencePack(evidence))
    assert answer_text(partial).endswith("Not answered: The test set.")


# --- Verified claims, images, repeated rating ---


def _verdicts(**labels):
    return VerificationResult(
        verdicts=[
            ClaimVerdict(
                claim_id=claim_id.replace("_", "-"),
                label=label,
                rationale="x",
                checks=[CheckResult(check=VerificationCheck.ENTAILMENT, passed=label == "supported")],
            )
            for claim_id, label in labels.items()
        ]
    )


def _checked_campaign(tmp_path, image=None):
    """E5 and E6 from one draft with three claims. E6's verifier rejected two of them, one wrongly."""
    question = make_question()
    corpus = StandInCorpus([question])
    corpus.image = lambda element_id: image
    evidence = corpus.evidence(corpus.gold[question.question_id][0])
    ids = [evidence.evidence_id]
    texts = {"cl-001": "Right and kept.", "cl-002": "Right but rejected.", "cl-003": "Wrong and rejected."}
    claims = [Claim(claim_id=i, kind=ClaimKind.FACT, text=t, evidence_ids=ids) for i, t in texts.items()]
    report = make_report(question, "x", [evidence]).model_copy(update={"claims": claims})
    draft = DraftReport(claims=claims, sections=[])
    store = make_store(tmp_path, [question], ("E5", "E6"))
    store.save_answer(make_answer(question, "E5", report, first_draft=draft, shared_draft_id="d"))
    kept = report.model_copy(update={"claims": claims[:1]})
    verdicts = _verdicts(cl_001="supported", cl_002="unsupported", cl_003="unsupported")
    checked = {"first_draft": draft, "first_verification": verdicts, "verification": verdicts}
    store.save_answer(make_answer(question, "E6", kept, shared_draft_id="d", **checked))
    return store, [question], corpus


def test_rejected_claims_are_rated_and_the_verifiers_mistakes_are_counted(tmp_path):
    store, questions, corpus = _checked_campaign(tmp_path)
    path, _, count = export_sheet(store, questions, corpus)
    sheet = _payload(path)
    assert count == 3  # each claim once, although E5 and E6 both have it
    file = _file(tmp_path / "a.json", sheet, "Ann", lambda t: 1.0)
    data = json.loads(file.read_text())
    texts = {c["code"]: c["claim"] for c in sheet["claims"]}
    for claim in data["claims"]:
        claim["label"] = "unsupported" if texts[claim["blind_code"]].startswith("Wrong") else "supported"
    file.write_text(json.dumps(data))
    import_ratings(store, file)
    result = analyse(store, questions, corpus, PRICES)
    assert result.verifier_errors() == {"E6": VerifierErrors(kept=1, kept_wrong=0, rejected=2, rejected_right=1)}
    assert len(result.claims_vs_human("verifier")) == 3
    assert "| E6 | 1 | 0 | 2 | 1 |" in render_report(result)


async def test_a_draft_checked_in_real_use_is_not_checked_again(tmp_path):
    store, questions, _ = _checked_campaign(tmp_path)
    rated = {("E5", questions[0].question_id, "cl-001"): "supported", ("E6", questions[0].question_id, "cl-001"): "x"}
    assert await check_verifier(store, rated, CONFIGS["E6"], ScriptedModel(lambda r: 1 / 0), None) == 0


def test_the_rater_sees_the_image_behind_a_reading(tmp_path):
    store, questions, corpus = _checked_campaign(tmp_path, image="data:image/jpeg;base64,AAAA")
    answer = store.answers()["E5", questions[0].question_id]
    reading = VisualInterpretation(element_id="PMC1-fig-1", model="m", prompt_sha="s", description="The bar shows 0.9.")
    figure = make_evidence("PMC1", 2, "Fig. 1 Results.", "Figure 1", "PMC1-fig-1", EvidenceKind.FIGURE)
    figure = figure.model_copy(update={"interpretation": reading})
    report = make_report(questions[0], "The bar is at 0.9.", [figure])
    store.save_answer(answer.model_copy(update={"result": answer.result.model_copy(update={"report": report})}))
    sheet = _payload(export_sheet(store, questions, corpus)[0])
    source = next(c for c in sheet["claims"] if "bar" in c["claim"])["sources"][0]
    assert source["reading"] == "The bar shows 0.9."
    assert sheet["images"][source["image"]].startswith("data:image/jpeg")
    import_ratings(store, _file(tmp_path / "a.json", sheet, "Ann", lambda t: 1.0))
    support = analyse(store, questions, corpus, PRICES).human_support()
    assert support["a reading from an image"].total() == 1


def test_the_same_person_can_rate_a_part_again(tmp_path):
    questions = make_questions(texts=30, unanswerable=2)
    store = make_store(tmp_path, questions, ("E1", "E2"))
    corpus = _fill(store, questions, {"E1": RIGHT, "E2": WRONG})
    first = _payload(export_sheet(store, questions, corpus)[0])
    again = _payload(export_sheet(store, questions, corpus, name="rating-sheet-again", again=True)[0])
    assert (len(again["questions"]), again["claims"], again["rater_suffix"]) == (20, [], AGAIN)
    assert first["sheet"] != again["sheet"]  # else the browser would show the first ratings
    import_ratings(store, _file(tmp_path / "a.json", first, "Ann", lambda t: float(RIGHT in t)))
    import_ratings(store, _file(tmp_path / "b.json", again, "Ann" + AGAIN, lambda t: float(RIGHT in t)))
    assert "| Main rater, second time | 40 | 100% | 1.00 |" in render_report(analyse(store, questions, corpus, PRICES))


# --- Judge and report ---


async def test_an_unchanged_answer_is_graded_once_for_both_conditions(tmp_path):
    questions = make_questions(texts=3, unanswerable=0)
    store = make_store(tmp_path, questions, ("E5", "E6"))
    _fill(store, questions, {"E5": RIGHT, "E6": RIGHT})
    model = stand_in_judge_model()
    await judge_all(store, to_judge(store, questions, NAME), Judge(model, stand_in=True))
    assert len(model.requests) == 6  # a grade and a claim check for each of 3 answers, not of 6
    found = load_judgements(store)
    assert len(found) == 6
    assert all(found["E5", q.question_id].grade == found["E6", q.question_id].grade for q in questions)
    # The same after a restart: E6 was not graded yet.
    (store.directory / "judgements" / "E6" / f"{questions[0].question_id}.json").unlink()
    model = stand_in_judge_model()
    await judge_all(store, to_judge(store, questions, NAME), Judge(model, stand_in=True))
    assert model.requests == []


async def test_the_whole_system_is_compared_with_text_rag(tmp_path):
    questions = make_questions(texts=3, unanswerable=1)
    ids = tuple(CONFIGS)
    store = make_store(tmp_path, questions, ids)
    corpus = _fill(store, questions, dict.fromkeys(ids, RIGHT))
    await _judged(store, questions)
    result = analyse(store, questions, corpus, PRICES)
    assert len(result.pairs()) == 8
    assert "| E6 vs E1 (whole system) |" in render_report(result)


def test_runs_cut_by_the_budget_are_reported(tmp_path):
    questions = make_questions(texts=2, unanswerable=0)
    store = make_store(tmp_path, questions, ("E3", "E4"))
    corpus = StandInCorpus(questions)
    cut = RunError(node="evidence", code="budget", message="limit", recovered=True, at=utc_now())
    for n, question in enumerate(questions):
        store.save_answer(make_answer(question, "E3", make_refusal(question)))
        store.save_answer(make_answer(question, "E4", make_refusal(question), errors=[cut] if n else []))
    result = analyse(store, questions, corpus, PRICES)
    assert any("the budget refused a step: E4 1." in w for w in result.warnings)
    assert "recovery" not in result.scores["E4", questions[1].question_id]  # a limit is not a fault


def test_no_wording_reveals_the_condition():
    report = make_report(make_question(), "It is 0.9.", [make_evidence("PMC1", 2, "It is 0.9.")])
    note = "2 drafted statements were left out, because the papers do not support them."

    def text(reason):
        return answer_text(report.model_copy(update={"abstention_reason": reason}))

    assert text(note) == text(None) == "- It is 0.9."
    assert (
        text(f"No size is given. {note}")
        == text("No size is given.")
        == "- It is 0.9.\nNot answered: No size is given."
    )
    empty = ComparisonCell(text="removed: not supported", state=CellState.NOT_SUPPORTED)
    table = ComparisonTable(title="T", columns=["AUC"], rows=[ComparisonRow(subject="A", cells=[empty])])
    assert answer_text(report.model_copy(update={"tables": [table]})) == text(None)
