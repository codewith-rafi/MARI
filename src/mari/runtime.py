"""Event loop choice. Import has no side effects."""

from __future__ import annotations

import asyncio
import selectors
import sys
from collections.abc import Coroutine
from typing import Any


def new_event_loop() -> asyncio.AbstractEventLoop:
    """psycopg's async driver, used by the LangGraph checkpointer, cannot run on Windows' default loop."""
    if sys.platform == "win32":
        return asyncio.SelectorEventLoop(selectors.SelectSelector())
    return asyncio.new_event_loop()


def run[T](coroutine: Coroutine[Any, Any, T]) -> T:
    with asyncio.Runner(loop_factory=new_event_loop) as runner:
        return runner.run(coroutine)


def checkpoint_serializer() -> Any:
    """LangGraph serializer that will only rebuild our own contract types from a checkpoint."""
    import importlib
    import pkgutil

    from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
    from pydantic import BaseModel

    from . import contracts

    allowed = []
    for info in pkgutil.iter_modules(contracts.__path__):
        module = importlib.import_module(f"{contracts.__name__}.{info.name}")
        for name, item in vars(module).items():
            if isinstance(item, type) and item.__module__ == module.__name__ and issubclass(item, BaseModel | str):
                allowed.append((module.__name__, name))
    return JsonPlusSerializer(allowed_msgpack_modules=allowed)
