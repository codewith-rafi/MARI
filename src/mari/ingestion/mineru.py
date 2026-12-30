"""Run MinerU and read its output.

MinerU is started as a command in its own environment: it needs ``openai<3`` while the platform uses version 3.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import zipfile
from pathlib import Path
from typing import Any

#: A parsed paper is a few megabytes. The limit stops a damaged or hostile archive from filling memory.
_MAX_JSON_BYTES = 200 * 1024 * 1024


class ParserError(RuntimeError):
    pass


def run_mineru(command: str, pdf: Path, output: Path, tier: str, timeout_s: float) -> None:
    """Parse ``pdf`` into the zip file ``output``. The file appears only when parsing succeeded."""
    partial = output.with_name(f"partial-{output.name}")
    partial.unlink(missing_ok=True)
    arguments = [
        *shlex.split(command, posix=os.name != "nt"),
        "parse",
        str(pdf),
        "--output",
        str(partial),
        "--format",
        "zip",
        "--tier",
        tier,
    ]
    if tier == "flash":  # otherwise it downloads recognition models for pages with little text
        arguments += ["--ocr-mode", "txt"]
    try:
        result = subprocess.run(
            arguments, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout_s
        )
    except FileNotFoundError as error:
        raise ParserError(f"MinerU could not be started: '{arguments[0]}' was not found") from error
    except subprocess.TimeoutExpired as error:
        raise ParserError(f"MinerU did not finish within {timeout_s:.0f} seconds") from error
    if result.returncode != 0 or not partial.is_file():
        detail = (result.stderr or result.stdout).strip()[-600:]
        raise ParserError(f"MinerU failed (exit code {result.returncode}): {detail}")
    partial.replace(output)


def read_middle_json(archive: Path) -> dict[str, Any]:
    try:
        with zipfile.ZipFile(archive) as bundle:
            info = bundle.getinfo("middle_json.json")
            if info.file_size > _MAX_JSON_BYTES:
                raise ParserError(f"{archive.name}: middle_json.json is unexpectedly large")
            data = json.loads(bundle.read(info))
    except (zipfile.BadZipFile, KeyError, json.JSONDecodeError) as error:
        raise ParserError(f"{archive.name} is not a MinerU result") from error
    if "pages" not in data or "metadata" not in data:
        raise ParserError(f"{archive.name} has an unknown MinerU format")
    return data
