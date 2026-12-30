"""MCP, verifier and part checks, and the whole path through the real agents. Only the model's replies are scripted."""

from __future__ import annotations

import asyncio
import base64
import io
import socket
from types import SimpleNamespace

import pytest
from eval_helpers import (
    CONFIGS,
    make_answer,
    make_evidence,
    make_question,
    make_report,
    make_store,
    make_usage,
    version,
)
from fakes import FakeReader, Script, make_backends
from langgraph.checkpoint.memory import InMemorySaver
from PIL import Image
from typer.testing import CliRunner

from mari.agents.service import QuestionRunner
from mari.agents.system import AgentSystem
from mari.config import PROJECT_ROOT, get_settings
from mari.contracts.base import utc_now
from mari.contracts.benchmark import GoldEvidence, QuestionType
from mari.contracts.documents import VISUAL_KINDS
from mari.contracts.evidence import EvidenceRecord
from mari.contracts.mcp_tools import ToolErrorCode
from mari.contracts.report import VerdictLabel
from mari.contracts.retrieval import RankedIds
from mari.contracts.trace import RunError
from mari.evaluation import cli
from mari.evaluation.analysis import analyse, write_outputs
from mari.evaluation.components import check_graph, check_search, check_visual_search, render_graph, render_search
from mari.evaluation.matching import StoredSources
from mari.evaluation.mcp_check import check_mcp, make_cases, render_mcp
from mari.evaluation.runner import CampaignRunner
from mari.evaluation.standin import StandInAnswerer, StandInCorpus
from mari.evaluation.verifier_check import check_verifier, load_verifier_runs
from mari.evaluation.wiring import PlatformAnswerer, failed_run, read_overview
from mari.mcp_server.client import ToolClient
from mari.mcp_server.server import create_server, serve, tool_error
from mari.providers.pricing import PriceTable
from mari.runtime import checkpoint_serializer

PRICES = PriceTable.load(PROJECT_ROOT / "configs" / "pricing.yaml")
QUOTE = "AlphaCXR reached an F1 score of 0.81 on CheXpert."


def _questions():
    gold = GoldEvidence(paper_id="PMC1", page=2, quote=QUOTE)
    relation = {"source": "AlphaCXR", "relation": "EVALUATED_ON", "target": "CheXpert"}
    text = make_question(1, question="What F1 did AlphaCXR reach on CheXpert?", evidence=[gold.model_dump()],
                         expected_answer="0.81", relations=[relation])  # fmt: skip
    label = GoldEvidence(paper_id="PMC1", page=2, label="Figure 1")
    figure = make_question(2, QuestionType.FIGURE, question="What does the architecture of AlphaCXR look like?",
                           evidence=[label.model_dump()], paper_ids=["PMC1"])  # fmt: skip
    return [text, figure]


# --- MCP ---


async def test_the_mcp_layer_passes_its_own_check(tmp_path):
    backends = make_backends(tmp_path)
    report = await check_mcp(create_server(backends), backends.repository, backends.files, per_tool=3)
    assert [name for name, ok in report.discovery.items() if not ok] == []
    assert [(r.case.case_id, r.case.arguments, r.detail) for r in report.cases if not r.passed] == []
    assert [f.name for f in report.faults if not f.passed] == []
    assert report.skipped == []
    assert {o.tool for o in report.overhead} == {"search_papers", "get_passage", "get_visual", "check_quote"}
    assert "Problems" not in render_mcp(report)


async def test_a_broken_server_does_not_pass(tmp_path):
    backends = make_backends(tmp_path)

    async def before(tool):
        if tool == "check_quote":
            raise tool_error(ToolErrorCode.INTERNAL, "bug")
        if tool == "query_graph":
            raise tool_error(ToolErrorCode.UNAVAILABLE, "Neo4j is down")

    report = await check_mcp(create_server(backends, before), backends.repository, backends.files, per_tool=1)
    failed = {r.case.tool for r in report.cases if not r.passed}
    assert failed == {"check_quote"}
    assert len(report.skipped) == 1 and report.skipped[0].startswith("query_graph")
    assert "check_quote-" in render_mcp(report)


async def test_the_mcp_check_works_over_http(tmp_path):
    backends = make_backends(tmp_path)
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{free.getsockname()[1]}/mcp"
    task = asyncio.create_task(serve(create_server(backends), url))
    try:
        for _ in range(100):
            await asyncio.sleep(0.05)
            try:
                async with ToolClient(url, retries=0):
                    break
            except Exception:
                continue
        report = await check_mcp(url, backends.repository, backends.files, per_tool=2)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    assert all(report.discovery.values()) and all(r.passed for r in report.cases)
    assert all(o.http_ms and o.http_ms > 0 for o in report.overhead)


def test_cases_are_the_same_every_time(tmp_path):
    repository = make_backends(tmp_path).repository
    assert make_cases(repository) == make_cases(repository)


# --- What was stored about the papers ---


def test_stored_figures_and_evidence_are_found_again(tmp_path):
    backends = make_backends(tmp_path)
    sources = StoredSources(backends.repository, backends.files)
    figure = backends.repository.elements("PMC1", kinds=VISUAL_KINDS)[0]
    Image.new("RGB", (3000, 1500), "white").save(backends.files.image(figure))
    head, data = sources.image(figure.element_id).split(",")
    assert head == "data:image/jpeg;base64"
    with Image.open(io.BytesIO(base64.b64decode(data))) as picture:
        assert picture.size == (1600, 800)
    record = EvidenceRecord.from_visual(figure)
    assert sources.record(record.evidence_id) == record
    chunk = backends.repository.chunks("PMC1")[0]
    assert sources.record(EvidenceRecord.from_chunk(chunk).evidence_id).quote == chunk.text
    assert sources.record("unknown") is None


# --- Search and graph alone ---


async def test_search_is_measured_once_for_each_setting(tmp_path):
    backends, questions = make_backends(tmp_path), _questions()
    found = await check_search(backends.passages, questions, list(CONFIGS.values()))
    assert list(found) == ["E1", "E2", "E3"]
    assert found["E1"][questions[0].question_id]["recall_5"] == 1
    images = await check_visual_search(backends.visuals, questions)
    assert images == {questions[1].question_id: 1}
    assert "| as in E2 | 2 |" in render_search(found, images, "test")


async def test_relations_are_looked_up_in_the_graph(tmp_path):
    backends, questions = make_backends(tmp_path), _questions()
    missing = {"source": "Nobody", "relation": "USES", "target": "CheXpert"}
    questions.append(make_question(3, relations=[missing]))
    checks = await check_graph(backends.graph, questions)
    assert checks[-1].outcome == "unknown name"
    assert len(checks) == 2
    assert "Nobody" in render_graph(checks, "dev")


# --- The system's own verifier ---


async def test_the_verifier_is_run_on_rated_claims_only_once(tmp_path):
    backends, question = make_backends(tmp_path), _questions()[0]
    store = make_store(tmp_path / "x", [question], ("E1", "E2"))
    evidence = [make_evidence("PMC1", 2, QUOTE)]
    for name in ("E1", "E2"):
        store.save_answer(make_answer(question, name, make_report(question, QUOTE, evidence)))
    rated = {("E1", question.question_id, "cl-001"): VerdictLabel.SUPPORTED}
    model = Script()
    async with ToolClient(create_server(backends)) as tools:
        assert await check_verifier(store, rated, CONFIGS["E6"], model, tools) == 1
        assert await check_verifier(store, rated, CONFIGS["E6"], model, tools) == 0
    runs = load_verifier_runs(store)
    assert list(runs) == [("E1", question.question_id)]
    assert [v.label for v in runs["E1", question.question_id].verdicts] == ["supported"]
    assert model.count("verification") == 1


# --- Everything together ---


@pytest.mark.skipif(not hasattr(QuestionRunner, "draft"), reason="needs the shared draft in the agents")
async def test_all_conditions_run_through_the_real_agents(tmp_path):
    backends, questions = make_backends(tmp_path), _questions()
    model = Script(
        direct={"answer": "x"},
        single_agent=[{"action": "search_passages", "arguments": {"query": QUOTE}}, {"action": "finish"}],
    )
    system = AgentSystem(llm=model, tools=create_server(backends), visuals=FakeReader(),
                         checkpointer=InMemorySaver(serde=checkpoint_serializer()))  # fmt: skip
    answerer = PlatformAnswerer(QuestionRunner(system, lambda config, versions: StandInAnswerer._manifest(config)))
    answerer.stand_in = True
    ids = ("E1", "E2", "E3", "E4", "E5", "E6")
    store = make_store(tmp_path / "x", questions[:1], ids)

    async def probe():
        return version()

    outcome = await CampaignRunner(store, answerer, questions[:1], probe, max_cost_usd=None).run()
    assert (outcome.completed, outcome.stopped) == (6, None)
    pages = tmp_path / "papers" / "PMC1"
    sources = StoredSources(backends.repository, backends.files)
    sources.page_text = lambda paper, page: QUOTE if page == 2 else ""
    assert pages.is_dir()

    result = analyse(store, questions[:1], sources, PRICES)
    for name in ids:
        scores = result.scores[name, questions[0].question_id]
        assert (scores["recall_10"], scores["gold_cited"], scores["location_accuracy"]) == (1, 1, 1), name
        assert (scores["completed"], scores["gold_shown"], scores["location_text"]) == (1, 1, 1), name
    e5, e6 = (store.answers()[name, questions[0].question_id].result for name in ("E5", "E6"))
    assert e5.report.claims == e6.first_draft.claims
    assert e6.first_verification is not None
    assert model.count("verification") == 1
    paid = [u.call_id for u in store.usage()]
    assert len(paid) == len(set(paid)) == len(model.requests)


def test_a_failed_draft_is_a_failed_run_of_each_condition():
    now, usage = utc_now(), make_usage(0.1)
    failure = SimpleNamespace(
        usage=[usage],
        tool_calls=[],
        errors=[RunError(node="synthesis", code="bad_output", message="x", recovered=False, at=now)],
        latency_ms=5.0,
        plan=None,
        manifest=StandInAnswerer._manifest(CONFIGS["E5"]),
        retrieved=RankedIds(chunk_ids=["PMC1-c0001"]),
    )
    runs = [failed_run(failure, "Why?", CONFIGS[name], "run-1") for name in ("E5", "E6")]
    assert [r.manifest.config_hash for r, _ in runs] == [CONFIGS["E5"].config_hash, CONFIGS["E6"].config_hash]
    assert [r.experiment_id for r, _ in runs] == ["E5", "E6"]
    assert {r.shared_draft_id for r, _ in runs} == {"run-1"} and runs[0][0].run_id != runs[1][0].run_id
    assert all(r.usage == [usage] and r.errors and ranked.chunk_ids for r, ranked in runs)


# --- Commands ---


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("MARI_DATA_DIR", str(tmp_path / "data"))
    get_settings.cache_clear()
    questions = [make_question(n, kind) for n, kind in enumerate(QuestionType, 1)]
    folder = tmp_path / "data" / "benchmark"
    folder.mkdir(parents=True)
    (folder / "test.jsonl").write_text("\n".join(q.model_dump_json() for q in questions), encoding="utf-8")
    yield tmp_path / "data"
    get_settings.cache_clear()


def _run(*arguments):
    return CliRunner().invoke(cli.app, list(arguments))


def test_the_demo_runs_from_start_to_report(home):
    result = _run("demo", "--split", "test")
    assert result.exit_code == 0, result.output
    folder = home / "experiments" / "stand-in-demo-test"
    assert "STAND-IN" in (folder / "report" / "report.md").read_text(encoding="utf-8")
    assert (folder / "ratings" / "rating-sheet.html").is_file()
    assert read_overview(get_settings()) is None
    assert "STAND-IN, not results" in _run("status").output
    assert _run("report", "--campaign", "stand-in-demo-test").exit_code == 0


def test_the_cost_is_shown_before_anything_starts(home):
    result = _run("run", "--split", "test", "--estimate-only")
    assert result.exit_code == 0, result.output
    assert "Expected cost" in result.output and "Worst case" in result.output
    assert not (home / "experiments").exists()
    refused = CliRunner().invoke(cli.app, ["run", "--split", "test"], input="n\n")
    assert "Start?" in refused.output
    assert not (home / "experiments").exists()


def test_mistakes_are_explained(home):
    assert "no dev.jsonl" in _run("run", "--split", "dev", "--estimate-only").output
    assert "Unknown condition" in _run("run", "--split", "test", "--only", "E9", "--estimate-only").output
    assert "There is no campaign" in _run("judge", "--campaign", "none").output


async def test_only_real_test_campaigns_reach_the_interface(home, tmp_path):
    questions = [make_question(n) for n in range(1, 3)]
    store = make_store(home / "experiments", questions, ("E1", "E2"), stand_in=False)

    write_outputs(store, analyse(store, questions, StandInCorpus(questions), PRICES))
    assert [e.experiment_id for e in read_overview(get_settings()).experiments] == ["E1", "E2"]
