"""Commands for the experiments: ``python -m mari.evaluation``. Works the same on Windows, macOS and Linux."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Annotated

import typer

from ..config import Settings, get_settings
from ..contracts.base import utc_now
from ..contracts.benchmark import BenchmarkQuestion, ReviewStatus, Split
from ..contracts.experiment import ExperimentConfig, load_experiments
from ..db.repository import Repository
from ..mcp_server.client import ToolClient, ToolsUnavailable
from ..problems import run_command
from ..providers.llm import LLMError, OpenAICompatibleModel
from ..runtime import run as run_async
from ..storage import PaperFiles
from . import wiring
from .analysis import analyse, write_outputs
from .benchmark import benchmark_sha, load_questions
from .costs import OFF_PEAK, PEAK, CostLine, estimate, spent, total
from .judge import Judge, JudgeSettings, judge_all, load_judgements, to_judge
from .matching import Sources
from .mcp_check import check_mcp, render_mcp
from .ragas_scores import make_client, score_all
from .rating import Ratings, export_sheet, import_ratings
from .records import (
    STAND_IN_NOTICE,
    STAND_IN_PREFIX,
    Campaign,
    CampaignError,
    CampaignStore,
    StoredAnswer,
    write_atomically,
)
from .runner import CampaignRunner, Progress, left_to_do, pending
from .standin import NAME as STAND_IN
from .standin import StandInAnswerer, StandInCorpus, stand_in_judge_model, stand_in_version
from .verifier_check import check_verifier
from .versions import version_probe

app = typer.Typer(no_args_is_help=True, pretty_exceptions_show_locals=False, help=__doc__)

CampaignName = Annotated[str, typer.Option("--campaign", help="Name of the campaign.")]
BenchmarkDir = Annotated[
    Path | None, typer.Option("--benchmark", help="Folder with dev.jsonl and test.jsonl. Default: data/benchmark.")
]


def _fail(message: str) -> typer.Exit:
    typer.secho(message, fg=typer.colors.RED, err=True)
    return typer.Exit(1)


def _store(settings: Settings, name: str) -> CampaignStore:
    return CampaignStore(wiring.experiments_dir(settings) / name)


def _questions(settings: Settings, directory: Path | None, split: Split) -> list[BenchmarkQuestion]:
    folder = directory or settings.data_dir / "benchmark"
    if not (folder / f"{split.value}.jsonl").is_file():
        raise CampaignError(f"There is no {split.value}.jsonl in {folder}. Name the folder with --benchmark.")
    return load_questions(folder, split)


def _open(settings: Settings, name: str, directory: Path | None) -> tuple[CampaignStore, list[BenchmarkQuestion]]:
    """An existing campaign with its questions as they are now."""
    store = _store(settings, name)
    campaign = store.campaign()
    questions = _questions(settings, directory, campaign.split)
    return store, [q for q in questions if q.question_id in campaign.question_ids]


def _money(value: float | None) -> str:
    return "unknown" if value is None else f"${value:,.2f}"


def _show_estimate(lines: Sequence[CostLine]) -> None:
    typer.echo(f"{'':7}{'questions':>9}{'tokens each':>13}{'cost':>18}{'worst case':>12}  based on")
    for x in lines:
        cost = f"{_money(x.off_peak)} - {_money(x.peak)}"
        basis = f"{x.measured_on} earlier answers" if x.measured_on else "a rough guess"
        tokens = round(x.tokens.input + x.tokens.output)
        typer.echo(f"{x.name:7}{x.questions:9}{tokens:13,}{cost:>18}{_money(x.ceiling):>12}  {basis}")
    low, high = total(x.off_peak for x in lines), total(x.peak for x in lines)
    typer.echo(f"Expected cost of answering: {_money(low)} off-peak, {_money(high)} at peak hours.")
    typer.echo(
        f"Worst case, if every answer used its whole budget at peak hours: {_money(total(x.ceiling for x in lines))}"
    )
    if any(not x.measured_on for x in lines):
        typer.echo("A rough guess can be far off. Run the development questions first to measure it.")
    if any("+" in x.name for x in lines):
        typer.echo("Two setups joined by + share one draft for each question, which is paid once.")
    typer.echo("Grading with the 'judge' command is extra. It shows its own estimate.")


def _create_or_check(
    store: CampaignStore, name: str, split: Split, configs: list[ExperimentConfig], questions: list[BenchmarkQuestion],
    sha: str, parallel: int, seed: int, stand_in: bool,
) -> Campaign:  # fmt: skip
    campaign = Campaign(
        campaign_id=name, stand_in=stand_in, split=split, experiments=configs,
        question_ids=[q.question_id for q in questions], benchmark_sha256=sha, seed=seed, parallel=parallel,
        created_at=utc_now(),
    )  # fmt: skip
    if not store.exists:
        store.create(campaign)
        return campaign
    old = store.campaign()
    if old.split is not split or old.stand_in != stand_in:
        raise CampaignError(f"The campaign '{name}' was started with other questions. Choose another --campaign name.")
    now = {c.experiment_id: c.config_hash for c in configs}
    changed = [c.experiment_id for c in old.experiments if now.get(c.experiment_id, c.config_hash) != c.config_hash]
    if changed:
        raise CampaignError(
            f"The configuration of {', '.join(changed)} changed since '{name}' was started. "
            "Undo the change, or start a new campaign with another --campaign name."
        )
    # The answer key may be corrected during a campaign. Rejected questions leave it, and new wording is asked again.
    keep = [q for q in old.question_ids if q in set(campaign.question_ids)]
    updated = old.model_copy(update={"benchmark_sha256": sha, "question_ids": keep})
    if updated != old:
        store.create(updated)
    return updated


def _progress_line(item: Progress) -> None:
    typer.echo(f"[{item.done}/{item.total}] {item.message}  spent so far {_money(item.spent_usd)}")


@app.command()
def run(
    split: Annotated[Split, typer.Option(help="dev for tuning and cost measurement, test for the final results.")],
    campaign: Annotated[str | None, typer.Option(help="Same name continues, new name starts afresh.")] = None,
    only: Annotated[str | None, typer.Option(help="Conditions, such as E3,E4. Default: all.")] = None,
    limit: Annotated[
        int | None, typer.Option(min=1, help="Use only this many questions, evenly over the types.")
    ] = None,
    max_cost: Annotated[
        float | None, typer.Option(min=0, help="Stop when this many dollars are spent in total.")
    ] = None,
    parallel: Annotated[
        int, typer.Option(min=1, max=8, help="Questions at the same time. 1 gives clean latencies.")
    ] = 1,
    model_version: Annotated[
        str | None, typer.Option(help="Version behind the model name, if it can't be read.")
    ] = None,
    repeat_outdated: Annotated[bool, typer.Option(help="Answer again what an older model version answered.")] = False,
    estimate_only: Annotated[bool, typer.Option(help="Show the cost and stop.")] = False,
    yes: Annotated[bool, typer.Option("--yes", help="Do not ask before spending.")] = False,
    benchmark: BenchmarkDir = None,
    seed: Annotated[int, typer.Option(help="Order of questions and conditions.")] = 20261225,
) -> None:
    """Answer the questions under every condition. Continues where an interrupted run stopped."""
    settings = get_settings()
    try:
        name = campaign or f"{split.value}-1"
        folder = benchmark or settings.data_dir / "benchmark"
        questions = _questions(settings, benchmark, split)
        configs = list(load_experiments(settings.config_dir / "experiments").values())
        store = _store(settings, name)
        if store.exists:  # the first run decided on conditions and questions
            started = store.campaign()
            known = {c.experiment_id for c in started.experiments}
            configs = [c for c in configs if c.experiment_id in known]
            questions = [q for q in questions if q.question_id in started.question_ids]
            current = started
        else:
            configs, questions = _choose(configs, only), _spread(questions, limit)
            current = None
        prices = wiring.make_prices(settings)
        if current:
            left = left_to_do(pending(current, questions, store.answers(), store.drafts()))
        else:
            left = Counter({c.experiment_id: len(questions) for c in configs})
        remaining = {c.experiment_id: left[c.experiment_id] for c in configs}
        lines = estimate(
            configs, remaining, _earlier_answers(settings), prices, settings.llm.model, settings.llm.max_output_tokens
        )
        typer.echo(f"Campaign '{name}': {len(questions)} {split.value} questions, {', '.join(remaining)}.")
        drafts = sum(q.review is not ReviewStatus.APPROVED for q in questions)
        if split is Split.TEST and drafts:
            typer.secho(f"{drafts} test questions have not been checked by a person yet.", fg=typer.colors.YELLOW)
        _show_estimate(lines)
        if estimate_only:
            return
        if not sum(remaining.values()) and not repeat_outdated:
            typer.echo("Every answer is there. Next: the 'judge' command.")
            return
        if max_cost is None:
            typer.echo("No --max-cost is set, so only the budget of each answer limits the spending.")
        if not yes and not typer.confirm("Start?"):
            return
        sha = benchmark_sha(folder, split)
        _create_or_check(store, name, split, configs, questions, sha, parallel, seed, False)

        async def work() -> str | None:
            async with wiring.make_answerer(settings) as answerer:
                runner = CampaignRunner(
                    store, answerer, questions, version_probe(settings.llm, model_version), max_cost_usd=max_cost,
                    notify=_progress_line,
                )  # fmt: skip
                outcome = await runner.run(repeat_outdated)
            if len(outcome.versions) > 1:
                typer.secho("The model was updated during this run. Use --repeat-outdated.", fg=typer.colors.YELLOW)
            return outcome.stopped

        if stopped := run_async(work()):
            raise CampaignError(f"{stopped}\nWhat is finished is saved. Run the same command to continue.")
        typer.echo("Every answer is there. Next: the 'judge' command.")
    except CampaignError as error:
        raise _fail(str(error)) from None
    except KeyboardInterrupt:
        raise _fail("Stopped. What is finished is saved. Run the same command to continue.") from None


def _choose(configs: list[ExperimentConfig], only: str | None) -> list[ExperimentConfig]:
    if only is None:
        return configs
    wanted = {x.strip().upper() for x in only.split(",") if x.strip()}
    if unknown := wanted - {c.experiment_id for c in configs}:
        raise CampaignError(f"Unknown condition: {', '.join(sorted(unknown))}.")
    return [c for c in configs if c.experiment_id in wanted]


def _spread(questions: list[BenchmarkQuestion], limit: int | None) -> list[BenchmarkQuestion]:
    """The first questions of every type in turn."""
    if limit is None:
        return questions
    by_type: dict[str, list[BenchmarkQuestion]] = {}
    for question in questions:
        by_type.setdefault(question.type.value, []).append(question)
    longest = max(map(len, by_type.values()), default=0)
    turns = [group[i] for i in range(longest) for group in by_type.values() if i < len(group)]
    return turns[:limit]


def _earlier_answers(settings: Settings) -> list[StoredAnswer]:
    stores = (CampaignStore(p.parent) for p in wiring.experiments_dir(settings).glob("*/campaign.json"))
    return [answer for store in stores if not store.campaign().stand_in for answer in store.answers().values()]


@app.command()
def status(benchmark: BenchmarkDir = None) -> None:
    """List all campaigns and what is missing in each."""
    settings = get_settings()
    paths = sorted(wiring.experiments_dir(settings).glob("*/campaign.json"))
    if not paths:
        typer.echo("There are no campaigns yet.")
    for path in paths:
        try:
            store, questions = _open(settings, path.parent.name, benchmark)
        except CampaignError as error:
            typer.echo(f"{path.parent.name}: {error}")
            continue
        campaign, answers = store.campaign(), store.answers()
        left = left_to_do(pending(campaign, questions, answers, store.drafts())).total()
        cost = spent(store.usage())
        versions = sorted({a.model_version.name for a in answers.values()})
        note = "  STAND-IN, not results" if campaign.stand_in else ""
        typer.echo(f"{campaign.campaign_id}{note}")
        typer.echo(f"  answers {len(answers)}, left {left}, judged {len(load_judgements(store))}, spent {_money(cost)}")
        typer.echo(f"  model versions: {', '.join(versions) or 'none'}")


@app.command()
def judge(
    campaign: CampaignName,
    parallel: Annotated[int, typer.Option(min=1, max=32)] = 8,
    yes: Annotated[bool, typer.Option("--yes", help="Do not ask before spending.")] = False,
    benchmark: BenchmarkDir = None,
) -> None:
    """Grade the answers and check their citations with the judge model. Supports human rating, does not replace it."""
    settings = get_settings()
    try:
        store, questions = _open(settings, campaign, benchmark)
        endpoint, prices = JudgeSettings().endpoint(settings), wiring.make_prices(settings)
        todo = to_judge(store, questions, endpoint.model)
        if not todo:
            typer.echo("Everything is graded. Next: 'rating-sheet' or 'report'.")
            return
        # Two calls: the answer with its key, and the claims with their evidence.
        size = sum(4_000 + sum(len(e.quote) for e in a.result.report.evidence) // 3 for a, _ in todo if a.result.report)
        costs = [prices.cost(endpoint.model, size, 0, 1_500 * len(todo), when) for when in (OFF_PEAK, PEAK)]
        typer.echo(f"{len(todo)} answers to grade with {endpoint.model}.")
        typer.echo(f"Rough cost: {_money(costs[0])} off-peak, {_money(costs[1])} at peak hours.")
        if not yes and not typer.confirm("Start?"):
            return
        stopped = run_async(
            judge_all(store, todo, Judge(OpenAICompatibleModel(endpoint, prices)), parallel, _counter("graded"))
        )
        if stopped:
            raise CampaignError(f"Paused: {stopped}\nWhat is finished is saved. Run the same command to continue.")
        paid = [u for j in load_judgements(store).values() for u in j.usage]
        typer.echo(f"Done. Grading this campaign has cost {_money(spent(paid))}. Next: 'rating-sheet'.")
    except CampaignError as error:
        raise _fail(str(error)) from None
    except KeyboardInterrupt:
        raise _fail("Stopped. What is finished is saved. Run the same command to continue.") from None


def _counter(word: str) -> Callable[[int, int], None]:
    def show(done: int, of: int) -> None:
        if done % 10 == 0 or done == of:
            typer.echo(f"{done}/{of} {word}")

    return show


@app.command("rating-sheet")
def rating_sheet(
    campaign: CampaignName,
    claims: Annotated[int, typer.Option(min=0, help="Claims to check from each condition.")] = 20,
    second: Annotated[bool, typer.Option(help="Only the questions marked for an independent second person.")] = False,
    again: Annotated[
        bool, typer.Option(help="20 questions for the same person to rate once more, to measure consistency.")
    ] = False,
    benchmark: BenchmarkDir = None,
) -> None:
    """Make the page on which a person rates the answers without knowing which condition wrote them."""
    settings = get_settings()
    try:
        store, questions = _open(settings, campaign, benchmark)
        chosen = _second_check(benchmark or settings.data_dir / "benchmark") if second else None
        name = "rating-sheet" + ("-second" if second else "") + ("-again" if again else "")
        path, n_answers, n_claims = export_sheet(
            store, questions, _sources(settings, store, questions), claims, chosen, name, again
        )
        typer.echo(f"{n_answers} answers and {n_claims} claims are in {path}")
        typer.echo("It can contain figures whose licence forbids changed copies, so do not publish it.")
        typer.echo("Open the file in a browser. Do not open blind-key.json next to it before you have finished.")
    except CampaignError as error:
        raise _fail(str(error)) from None


def _sources(settings: Settings, store: CampaignStore, questions: list[BenchmarkQuestion]) -> Sources:
    return StandInCorpus(questions) if store.campaign().stand_in else wiring.make_sources(settings)


def _second_check(folder: Path) -> set[str]:
    lines = (folder / "annotations.jsonl").read_text(encoding="utf-8").splitlines()
    return {note["question_id"] for note in map(json.loads, filter(None, lines)) if note.get("second_check")}


@app.command("add-ratings")
def add_ratings(file: Path, campaign: CampaignName) -> None:
    """Import a file saved from the rating page. The first rater to be imported counts as the main one."""
    try:
        ratings = import_ratings(_store(get_settings(), campaign), file)
        typer.echo(f"Added {len(ratings.answers)} answers and {len(ratings.claims)} claims rated by {ratings.rater}.")
    except (CampaignError, OSError, ValueError) as error:
        raise _fail(str(error)) from None


def _report(store: CampaignStore, questions: list[BenchmarkQuestion], sources: Sources, settings: Settings) -> None:
    result = analyse(store, questions, sources, wiring.make_prices(settings))
    files = write_outputs(store, result)
    for warning in result.warnings:
        typer.secho(f"- {warning}", fg=typer.colors.YELLOW)
    typer.echo(f"Wrote {', '.join(files)} to {store.directory / 'report'}")


@app.command()
def report(campaign: CampaignName, benchmark: BenchmarkDir = None) -> None:
    """Compute every measure, interval and comparison. Free, and can be repeated at any time."""
    settings = get_settings()
    try:
        store, questions = _open(settings, campaign, benchmark)
        _report(store, questions, _sources(settings, store, questions), settings)
    except CampaignError as error:
        raise _fail(str(error)) from None


@app.command()
def ragas(
    campaign: CampaignName,
    parallel: Annotated[int, typer.Option(min=1, max=16)] = 4,
    yes: Annotated[bool, typer.Option("--yes", help="Do not ask before spending.")] = False,
    benchmark: BenchmarkDir = None,
) -> None:
    """Add Ragas faithfulness and context recall as a second opinion. Needs: uv run --with ragas==0.4.4 ..."""
    settings = get_settings()
    try:
        store, questions = _open(settings, campaign, benchmark)
        if store.campaign().stand_in:
            raise CampaignError("Stand-in answers are not graded by a real model.")
        endpoint = JudgeSettings().endpoint(settings)
        client = make_client(endpoint)
        typer.echo(f"Ragas makes 3 calls to {endpoint.model} for each answer. That costs about as much as 'judge'.")
        if not yes and not typer.confirm("Start?"):
            return
        scores = run_async(score_all(store, questions, endpoint, client, parallel, _counter("scored")))
        cost = wiring.make_prices(settings).cost(
            endpoint.model, sum(s.input_tokens for s in scores), 0, sum(s.output_tokens for s in scores), utc_now()
        )
        failed = sum(s.error is not None for s in scores)
        typer.echo(f"{len(scores)} answers scored, {failed} failed, at most {_money(cost)}. Next: 'report'.")
    except CampaignError as error:
        raise _fail(str(error)) from None


@app.command("check-verifier")
def check_verifier_command(
    campaign: CampaignName,
    yes: Annotated[bool, typer.Option("--yes", help="Do not ask before spending.")] = False,
    benchmark: BenchmarkDir = None,
) -> None:
    """Let the system's own verifier check the claims a person has rated. Needs the MCP server."""
    settings = get_settings()
    try:
        store, questions = _open(settings, campaign, benchmark)
        rated = Ratings(store, questions).main_claims
        if not rated:
            raise CampaignError("No claims have been rated yet. Rate some with 'rating-sheet' and 'add-ratings'.")
        if store.campaign().stand_in:
            raise CampaignError("Stand-in answers are not checked by a real model.")
        calls = len({where[:2] for where in rated})
        typer.echo(f"{len(rated)} rated claims in {calls} answers: about {calls} short calls to {settings.llm.model}.")
        if not yes and not typer.confirm("Start?"):
            return
        config = load_experiments(settings.config_dir / "experiments")["E6"]

        async def work() -> int:
            async with ToolClient(settings.mcp_url) as tools:
                llm = OpenAICompatibleModel(settings.llm, wiring.make_prices(settings))
                return await check_verifier(store, rated, config, llm, tools)

        typer.echo(f"{run_async(work())} answers checked. Next: 'report'.")
    except (CampaignError, ToolsUnavailable, LLMError) as error:
        raise _fail(str(error)) from None


def _save_check(settings: Settings, name: str, text: str, data: str) -> None:
    folder = wiring.experiments_dir(settings) / "checks"
    write_atomically(folder / f"{name}.md", text)
    write_atomically(folder / f"{name}.json", data)
    typer.echo(text)
    typer.echo(f"Saved as {folder / name}.md and .json")


@app.command("check-mcp")
def check_mcp_command() -> None:
    """Test discovery, schemas, errors, recovery and added time of the MCP layer. Free. Needs the MCP server."""
    settings = get_settings()
    try:
        repository = Repository.from_url(settings.database_url)
        report = run_async(check_mcp(settings.mcp_url, repository, PaperFiles(settings.papers_dir)))
        _save_check(settings, "mcp", render_mcp(report), report.model_dump_json(indent=1))
    except (CampaignError, ToolsUnavailable, ValueError) as error:
        raise _fail(str(error)) from None


@app.command("check-search")
def check_search_command(
    split: Annotated[
        Split, typer.Option(help="Tune on dev. Look at test only when the settings are final.")
    ] = Split.DEV,
    benchmark: BenchmarkDir = None,
) -> None:
    """Measure text and image search alone, with the question as the query. Free. Needs the search index."""
    settings = get_settings()
    try:
        questions = _questions(settings, benchmark, split)
        configs = list(load_experiments(settings.config_dir / "experiments").values())
        text, data = run_async(wiring.run_search_check(settings, questions, configs, split.value))
        _save_check(settings, f"search-{split.value}", text, data)
    except (CampaignError, ConnectionError) as error:
        raise _fail(str(error)) from None


@app.command("check-graph")
def check_graph_command(split: Annotated[Split, typer.Option()] = Split.DEV, benchmark: BenchmarkDir = None) -> None:
    """Look up every relationship of the answer key in the knowledge graph. Free. Needs Neo4j."""
    settings = get_settings()
    try:
        questions = _questions(settings, benchmark, split)
        text, data = run_async(wiring.run_graph_check(settings, questions, split.value))
        _save_check(settings, f"graph-{split.value}", text, data)
    except (CampaignError, ConnectionError) as error:
        raise _fail(str(error)) from None


@app.command()
def demo(
    split: Annotated[Split, typer.Option()] = Split.DEV,
    benchmark: BenchmarkDir = None,
) -> None:
    """Try the whole procedure with invented answers. Needs no key, no databases and no papers, and costs nothing."""
    settings = get_settings()
    name = f"{STAND_IN_PREFIX}demo-{split.value}"
    typer.secho(STAND_IN_NOTICE, fg=typer.colors.RED, bold=True)
    try:
        questions = _questions(settings, benchmark, split)
        store = _store(settings, name)
        configs = list(load_experiments(settings.config_dir / "experiments").values())
        sha = benchmark_sha(benchmark or settings.data_dir / "benchmark", split)
        _create_or_check(store, name, split, configs, questions, sha, 4, 1, True)
        corpus = StandInCorpus(questions)

        async def work() -> None:
            answerer = StandInAnswerer(questions, corpus)
            await CampaignRunner(store, answerer, questions, stand_in_version, max_cost_usd=None).run()
            await judge_all(store, to_judge(store, questions, STAND_IN), Judge(stand_in_judge_model(), stand_in=True))

        run_async(work())
        path, _, _ = export_sheet(store, questions, corpus)
        _report(store, questions, corpus, settings)
        typer.echo(f"The rating page is {path}")
    except CampaignError as error:
        raise _fail(str(error)) from None


def main() -> None:
    run_command(app)
