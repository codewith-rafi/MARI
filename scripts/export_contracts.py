"""Write the contracts as JSON Schema and OpenAPI, for the interface and for reading. Run after any contract change.

``--check`` only reports whether the files are up to date.
"""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

from pydantic.json_schema import models_json_schema

from mari.api.app import create_app
from mari.config import PROJECT_ROOT, Settings
from mari.contracts.base import Contract
from mari.contracts.mcp_tools import PROMPTS, RESOURCES, SERVER_NAME, TOOLS
from mari.db.repository import Repository

MODULES = [
    "corpus",
    "documents",
    "evidence",
    "graph",
    "retrieval",
    "report",
    "experiment",
    "trace",
    "agents",
    "mcp_tools",
    "benchmark",
    "api",
]


def build() -> dict[str, object]:
    settings = Settings(_env_file=None)
    files: dict[str, object] = {}
    for name in MODULES:
        module = importlib.import_module(f"mari.contracts.{name}")
        models = [
            m
            for m in vars(module).values()
            if isinstance(m, type) and issubclass(m, Contract) and m.__module__ == module.__name__
        ]
        _, schema = models_json_schema([(m, "serialization") for m in models], ref_template="#/$defs/{model}")
        files[f"schemas/{name}.json"] = schema
    files["openapi.json"] = create_app(settings, Repository.from_url("sqlite://")).openapi()
    files["mcp.json"] = {
        "server": SERVER_NAME,
        "tools": [
            {
                "name": name,
                "description": tool.description,
                "inputSchema": tool.input.model_json_schema(),
                "outputSchema": tool.output.model_json_schema(mode="serialization"),
            }
            for name, tool in TOOLS.items()
        ],
        "resources": dict(RESOURCES),
        "prompts": dict(PROMPTS),
    }
    return files


def main() -> int:
    stale = []
    for name, content in build().items():
        path = Path(PROJECT_ROOT) / "contracts" / name
        text = json.dumps(content, indent=2, ensure_ascii=False) + "\n"
        if path.exists() and path.read_text(encoding="utf-8") == text:
            continue
        stale.append(name)
        if "--check" not in sys.argv:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8", newline="\n")
    print("changed:" if stale else "contracts are up to date", *stale)
    return 1 if stale and "--check" in sys.argv else 0


if __name__ == "__main__":
    sys.exit(main())
