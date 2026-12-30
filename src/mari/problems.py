"""Turns "a database is not running" into one line that says what to do, instead of a traceback."""

from __future__ import annotations

import sys
import warnings
from collections.abc import Callable, Iterator


def _chain(error: BaseException) -> Iterator[BaseException]:
    """The error, the members of its groups, and everything that caused them."""
    waiting, seen = [error], set()
    while waiting:
        item = waiting.pop(0)
        if id(item) in seen:
            continue
        seen.add(id(item))
        yield item
        if isinstance(item, BaseExceptionGroup):
            waiting += item.exceptions
        waiting += [cause for cause in (item.__cause__, item.__context__) if cause is not None]


def explain(error: BaseException) -> str | None:
    """What to do about a database that cannot be used, or None for any other error."""
    import neo4j.exceptions
    import psycopg
    import psycopg_pool
    import sqlalchemy.exc
    from qdrant_client.http.exceptions import ResponseHandlingException

    start = "Start Docker Desktop, wait until it is running, and run: docker compose up -d --wait"
    for item in _chain(error):
        if isinstance(item, sqlalchemy.exc.OperationalError | psycopg.OperationalError | psycopg_pool.PoolTimeout):
            if "password authentication failed" in str(item):
                return "PostgreSQL refused the password in MARI_DATABASE_URL. See the table of problems in README.md."
            return f"PostgreSQL does not answer. {start}"
        if isinstance(item, ResponseHandlingException):
            return f"Qdrant does not answer. {start}"
        if isinstance(item, neo4j.exceptions.AuthError):
            return "Neo4j refused the password in MARI_NEO4J_PASSWORD. See the table of problems in README.md."
        if isinstance(item, neo4j.exceptions.ServiceUnavailable):
            return f"Neo4j does not answer. {start}"
    return None


def run_command(app: Callable[[], object]) -> None:
    """Run a command line program. Its own errors keep their traceback."""
    # A Windows console may use a code page that cannot print every character in a paper title.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    warnings.filterwarnings("ignore", "Failed to obtain server version")  # the line below says it better
    try:
        app()
    except Exception as error:
        message = explain(error)
        if message is None:
            raise
        print(message, file=sys.stderr)
        raise SystemExit(1) from None
