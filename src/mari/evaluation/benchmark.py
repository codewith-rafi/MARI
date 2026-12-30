"""Loading the benchmark questions."""

from __future__ import annotations

import hashlib
from pathlib import Path

from ..contracts.base import short_hash
from ..contracts.benchmark import BenchmarkQuestion, ReviewStatus, Split


def load_questions(directory: Path, split: Split) -> list[BenchmarkQuestion]:
    """Questions of one split, without those the reviewer rejected."""
    path = directory / f"{split.value}.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    questions = [BenchmarkQuestion.model_validate_json(line) for line in lines if line.strip()]
    ids = [q.question_id for q in questions]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path.name} contains the same question_id twice")
    if wrong := [q.question_id for q in questions if q.split is not split]:
        raise ValueError(f"{path.name} contains questions of another split: {', '.join(wrong)}")
    return [q for q in questions if q.review is not ReviewStatus.REJECTED]


def benchmark_sha(directory: Path, split: Split) -> str:
    return hashlib.sha256((directory / f"{split.value}.jsonl").read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def question_hash(question: BenchmarkQuestion) -> str:
    """Identifies what the system was asked. Correcting the answer key does not make an answer outdated."""
    return short_hash(question.question)


def answer_key_hash(question: BenchmarkQuestion) -> str:
    """Identifies what an answer is graded against."""
    return short_hash(question.question, question.expected_answer, question.rubric, question.should_abstain)
