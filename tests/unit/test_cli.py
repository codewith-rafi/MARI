"""Problems that a user meets on the command line: databases that are off, broken downloads, a port in use."""

from __future__ import annotations

import socket
import threading

import pytest
from sqlalchemy import create_engine

from mari import cli
from mari.problems import explain, run_command


def test_a_stopped_database_gives_one_line(capsys):
    def command():
        create_engine("postgresql+psycopg://mari:x@127.0.0.1:1/mari").connect()

    with pytest.raises(SystemExit):
        run_command(command)
    printed = capsys.readouterr().err
    assert "PostgreSQL does not answer. Start Docker Desktop" in printed
    assert "Traceback" not in printed


def test_a_stopped_database_is_found_inside_a_group():
    from neo4j.exceptions import ServiceUnavailable

    assert "Neo4j" in explain(ExceptionGroup("tasks", [ValueError(), ServiceUnavailable()]))
    assert explain(ValueError("a bug")) is None


def test_a_broken_connection_is_tried_again(monkeypatch):
    monkeypatch.setattr(cli.time, "sleep", lambda _: None)
    listener = socket.create_server(("127.0.0.1", 0))

    def serve():
        for body in (b"abc", b"abcdef"):  # the first answer stops in the middle
            connection, _ = listener.accept()
            connection.recv(4096)
            connection.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 6\r\nConnection: close\r\n\r\n" + body)
            connection.close()

    threading.Thread(target=serve, daemon=True).start()
    assert cli._read_url(f"http://127.0.0.1:{listener.getsockname()[1]}/paper.pdf") == b"abcdef"


def test_a_port_in_use_is_noticed():
    with socket.create_server(("127.0.0.1", 0)) as listener:
        port = listener.getsockname()[1]
        assert cli._in_use("127.0.0.1", port)
        assert cli._in_use("0.0.0.0", port)
    assert not cli._in_use("127.0.0.1", port)
