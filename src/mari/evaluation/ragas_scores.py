"""Ragas scores, as a second opinion next to our own measures.

Ragas needs about 90 packages, so it is not a dependency of the platform. The command is

    uv run --with ragas==0.4.4 python -m mari.evaluation ragas --campaign NAME
"""

from __future__ import annotations

import asyncio
import math
import os
from collections.abc import Callable, Sequence
from typing import Any

import openai

from ..config import ModelEndpoint
from ..contracts.base import Contract
from ..contracts.benchmark import BenchmarkQuestion
from .judge import answer_text, needs_judging
from .records import CampaignError, CampaignStore, StoredAnswer, write_atomically


class RagasScore(Contract):
    experiment_id: str
    question_id: str
    run_id: str
    judge_model: str
    faithfulness: float | None = None
    context_recall: float | None = None
    error: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0


class _Counter:
    """Counts tokens by wrapping the client before Ragas gets it."""

    def __init__(self, client: openai.AsyncOpenAI, extra_body: dict[str, Any]) -> None:
        self.input = self.output = 0
        original = client.chat.completions.create

        async def create(*args: Any, **kwargs: Any) -> Any:
            reply = await original(*args, **{"extra_body": extra_body, **kwargs})
            if reply.usage:
                self.input += reply.usage.prompt_tokens
                self.output += reply.usage.completion_tokens
            return reply

        client.chat.completions.create = create  # type: ignore[method-assign]


def _load() -> tuple[Any, Any, Any]:
    # Ragas reports usage to its makers unless told not to. It reads this when it is imported.
    os.environ["RAGAS_DO_NOT_TRACK"] = "true"
    try:
        from ragas.llms import llm_factory
        from ragas.metrics.collections import ContextRecall, Faithfulness
    except ImportError as error:
        raise CampaignError(
            "Ragas is not installed. Run: uv run --with ragas==0.4.4 python -m mari.evaluation ragas --campaign NAME"
        ) from error
    return llm_factory, Faithfulness, ContextRecall


def make_client(endpoint: ModelEndpoint) -> openai.AsyncOpenAI:
    if not (key := endpoint.api_key.get_secret_value()):
        raise CampaignError("No API key is set. Add MARI_LLM__API_KEY to .env.")
    return openai.AsyncOpenAI(base_url=endpoint.base_url, api_key=key, timeout=endpoint.timeout_s)


async def score_all(
    store: CampaignStore,
    questions: Sequence[BenchmarkQuestion],
    endpoint: ModelEndpoint,
    client: openai.AsyncOpenAI,
    parallel: int = 4,
    notify: Callable[[int, int], None] = lambda done, total: None,
) -> list[RagasScore]:
    llm_factory, faithfulness, context_recall = _load()
    by_id = {q.question_id: q for q in questions}
    folder = store.directory / "ragas"
    todo: list[tuple[StoredAnswer, BenchmarkQuestion]] = []
    for key, answer in store.answers().items():
        question = by_id.get(key[1])
        if question and needs_judging(answer) and answer.result.report and answer.result.report.evidence:
            path = folder / key[0] / f"{key[1]}.json"
            old = RagasScore.model_validate_json(path.read_text(encoding="utf-8")) if path.is_file() else None
            if old is None or old.error or old.run_id != answer.result.run_id or old.judge_model != endpoint.model:
                todo.append((answer, question))
    queue, scores = iter(todo), []

    async def one(answer: StoredAnswer, question: BenchmarkQuestion) -> RagasScore:
        report = answer.result.report
        assert report is not None
        own = client.copy()  # a client for each answer, so that tokens are counted for each answer
        counter = _Counter(own, endpoint.extra_body)
        llm = llm_factory(endpoint.model, client=own, temperature=0, max_tokens=8192)
        contexts = [
            e.quote + (f"\n{e.interpretation.description}" if e.interpretation else "") for e in report.evidence
        ]
        score = RagasScore(
            experiment_id=answer.key[0], question_id=answer.key[1], run_id=answer.result.run_id,
            judge_model=endpoint.model,
        )  # fmt: skip
        try:
            faithful = await faithfulness(llm=llm).ascore(
                user_input=question.question, response=answer_text(report), retrieved_contexts=contexts
            )
            recalled = await context_recall(llm=llm).ascore(
                user_input=question.question, retrieved_contexts=contexts, reference=question.expected_answer
            )
            score.faithfulness, score.context_recall = (
                None if math.isnan(x.value) else float(x.value) for x in (faithful, recalled)
            )
        except Exception as error:  # Ragas raises many types; one bad reply must not lose the others
            score.error = f"{type(error).__name__}: {error}"[:500]
        score.input_tokens, score.output_tokens = counter.input, counter.output
        return score

    async def worker() -> None:
        for answer, question in queue:
            score = await one(answer, question)
            write_atomically(folder / answer.key[0] / f"{answer.key[1]}.json", score.model_dump_json(indent=1))
            scores.append(score)
            notify(len(scores), len(todo))

    async with asyncio.TaskGroup() as group:
        for _ in range(parallel):
            group.create_task(worker())
    return scores


def load_scores(store: CampaignStore) -> dict[tuple[str, str], RagasScore]:
    found = [
        RagasScore.model_validate_json(p.read_text(encoding="utf-8"))
        for p in (store.directory / "ragas").glob("*/*.json")
    ]
    return {(s.experiment_id, s.question_id): s for s in found}
