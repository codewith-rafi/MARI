"""What a campaign stores, and where.

A campaign is one frozen setup: a split, a set of conditions and one benchmark file. Everything is plain JSON under
``data/experiments/<campaign>/``, one file per answer, so that an interrupted run loses at most the answer in progress:

    campaign.json                       what is being measured
    answers/<condition>/<question>.json one answer, raw
    drafts/<question>.json              the draft that two conditions continue from
    judgements/<condition>/<question>.json
    ratings/                            files from human raters
    interruptions.jsonl                 money spent on calls that never became an answer
"""

from __future__ import annotations

import os
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from pydantic import Field

from ..contracts.agents import SharedDraft
from ..contracts.api import RunStatus
from ..contracts.base import Contract, UtcDatetime
from ..contracts.benchmark import QuestionResult, Split
from ..contracts.experiment import ExperimentConfig
from ..contracts.trace import LLMUsage

STAND_IN_NOTICE = "STAND-IN DATA. No real model was used. These numbers only test the software and are not results."
STAND_IN_PREFIX = "stand-in-"


class ModelVersion(Contract):
    """Which weights were behind the model name, as far as the provider tells us."""

    name: str = Field(description="For example 'DeepSeek-V4.1-Flash-1214'.")
    source: str
    checked_at: UtcDatetime


class Campaign(Contract):
    campaign_id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{0,59}$")
    stand_in: bool
    split: Split
    experiments: list[ExperimentConfig]
    question_ids: list[str]
    benchmark_sha256: str
    seed: int
    parallel: int
    created_at: UtcDatetime


class StoredAnswer(Contract):
    campaign_id: str
    stand_in: bool
    question_hash: str
    model_version: ModelVersion
    status: RunStatus
    result: QuestionResult
    superseded: int = Field(default=0, description="How many earlier answers to this question were replaced.")

    @property
    def key(self) -> tuple[str, str]:
        return self.result.manifest.experiment_id, self.result.question_id


class StoredDraft(Contract):
    """Saved before either condition continues from it, so that an interruption costs no second draft."""

    campaign_id: str
    stand_in: bool
    question_id: str
    question_hash: str
    model_version: ModelVersion
    shared: SharedDraft
    superseded: int = 0


class Interruption(Contract):
    experiment_id: str
    question_id: str
    code: str
    message: str
    usage: list[LLMUsage] = []
    at: UtcDatetime


class CampaignError(RuntimeError):
    """A problem the person at the keyboard has to solve. The message says how."""


def write_atomically(path: Path, text: str) -> None:
    """Never leave a half-written file behind, whatever interrupts the program."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())
    for attempt in range(5):
        try:
            os.replace(temporary, path)
            return
        except PermissionError:  # Windows: a virus scanner or an open editor holds the old file for a moment
            if attempt == 4:
                raise
            time.sleep(0.2 * (attempt + 1))


class CampaignStore:
    def __init__(self, directory: Path) -> None:
        self.directory = directory

    @property
    def exists(self) -> bool:
        return (self.directory / "campaign.json").is_file()

    def campaign(self) -> Campaign:
        if not self.exists:
            raise CampaignError(f"There is no campaign in {self.directory}. Start one with the 'run' command.")
        return Campaign.model_validate_json((self.directory / "campaign.json").read_text(encoding="utf-8"))

    def create(self, campaign: Campaign) -> None:
        if campaign.stand_in != campaign.campaign_id.startswith(STAND_IN_PREFIX):
            raise CampaignError(f"Only stand-in campaigns, and all of them, have a name starting '{STAND_IN_PREFIX}'.")
        write_atomically(self.directory / "campaign.json", campaign.model_dump_json(indent=2))

    # --- Answers ---

    def answer_path(self, experiment_id: str, question_id: str) -> Path:
        return self.directory / "answers" / experiment_id / f"{question_id}.json"

    def save_answer(self, answer: StoredAnswer) -> None:
        path = self.answer_path(*answer.key)
        if path.is_file():  # keep what is replaced: a repeated answer must be visible in the record
            number = answer.superseded
            path.replace(path.with_name(f"{path.stem}.replaced-{number}.json.old"))
        write_atomically(path, answer.model_dump_json(indent=1))

    def answers(self) -> dict[tuple[str, str], StoredAnswer]:
        found = {}
        for path in sorted((self.directory / "answers").glob("*/*.json")):
            answer = StoredAnswer.model_validate_json(path.read_text(encoding="utf-8"))
            found[answer.key] = answer
        return found

    def replaced_answers(self) -> list[StoredAnswer]:
        return [
            StoredAnswer.model_validate_json(path.read_text(encoding="utf-8"))
            for path in sorted((self.directory / "answers").glob("*/*.json.old"))
        ]

    # --- Shared drafts ---

    def save_draft(self, draft: StoredDraft) -> None:
        path = self.directory / "drafts" / f"{draft.question_id}.json"
        if path.is_file():
            path.replace(path.with_name(f"{path.stem}.replaced-{draft.superseded}.json.old"))
        write_atomically(path, draft.model_dump_json(indent=1))

    def drafts(self) -> dict[str, StoredDraft]:
        return {draft.question_id: draft for draft in self._read_drafts("*.json")}

    def _read_drafts(self, pattern: str) -> list[StoredDraft]:
        paths = sorted((self.directory / "drafts").glob(pattern))
        return [StoredDraft.model_validate_json(path.read_text(encoding="utf-8")) for path in paths]

    # --- Money ---

    def usage(self) -> list[LLMUsage]:
        """Every model call that answering has paid for, once, also those whose answer was replaced or lost."""
        found = [u for a in [*self.answers().values(), *self.replaced_answers()] for u in a.result.usage]
        found += [u for d in [*self._read_drafts("*.json"), *self._read_drafts("*.json.old")] for u in d.shared.usage]
        found += [u for i in self.interruptions() for u in i.usage]
        return list({u.call_id: u for u in found}.values())

    # --- Interruptions ---

    def add_interruption(self, item: Interruption) -> None:
        path = self.directory / "interruptions.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(item.model_dump_json() + "\n")

    def interruptions(self) -> list[Interruption]:
        path = self.directory / "interruptions.jsonl"
        if not path.is_file():
            return []
        return [Interruption.model_validate_json(x) for x in path.read_text(encoding="utf-8").splitlines() if x]

    # --- One writer at a time ---

    @contextmanager
    def lock(self) -> Iterator[None]:
        """Two runs of one campaign would pay for every answer twice. The system frees the lock after a crash."""
        self.directory.mkdir(parents=True, exist_ok=True)
        with (self.directory / "campaign.lock").open("a+b") as stream:
            try:
                _lock(stream.fileno())
            except OSError as error:
                raise CampaignError("This campaign is already running in another window.") from error
            try:
                yield
            finally:
                _unlock(stream.fileno())


if sys.platform == "win32":
    import msvcrt

    def _lock(fd: int) -> None:
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)

    def _unlock(fd: int) -> None:
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)

else:
    import fcntl

    def _lock(fd: int) -> None:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def _unlock(fd: int) -> None:
        fcntl.flock(fd, fcntl.LOCK_UN)
