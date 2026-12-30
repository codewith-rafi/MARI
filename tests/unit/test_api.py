from __future__ import annotations

from functools import partial

import pytest
from fastapi.testclient import TestClient as _TestClient

from mari.api.app import create_app
from mari.config import Settings
from mari.contracts.evidence import EvidenceRecord
from mari.contracts.mcp_tools import ResolveEntityOutput
from mari.db.repository import Repository

#: The API answers only to this computer's own names.
TestClient = partial(_TestClient, base_url="http://localhost")


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(_env_file=None, data_dir=tmp_path, qdrant_url="http://127.0.0.1:1", neo4j_url="bolt://127.0.0.1:1")


@pytest.fixture
def repository(tmp_path, paper, document, chunk) -> Repository:
    repo = Repository.from_url(f"sqlite:///{(tmp_path / 'test.db').as_posix()}")
    repo.create_schema()
    repo.save_paper(paper, document, [chunk])
    repo.save_evidence([EvidenceRecord.from_chunk(chunk)])
    return repo


def test_papers_pages_and_evidence(settings, repository, chunk, figure):
    images = settings.papers_dir / "PMC1" / "images"
    images.mkdir(parents=True)
    (images / "PMC1-fig-1.png").write_bytes(b"png")
    client = TestClient(create_app(settings, repository))

    listing = client.get("/api/papers", params={"query": "x-ray ada"}).json()
    assert (listing["total"], listing["papers"][0]["figures"]) == (1, 1)
    assert client.get("/api/papers", params={"query": "ultrasound"}).json()["total"] == 0
    assert client.get("/api/papers/PMC1").json()["visuals"][0]["label"] == "Figure 1"
    assert [e["order"] for e in client.get("/api/papers/PMC1/pages/2").json()["elements"]] == [1, 2]
    assert client.get("/api/elements/PMC1-fig-1/image").content == b"png"
    record = EvidenceRecord.from_chunk(chunk)
    assert client.get(f"/api/evidence/{record.evidence_id}").json()["quote"] == record.quote


def test_errors_have_one_shape(settings, repository):
    client = TestClient(create_app(settings, repository))
    for path, status in [("/api/papers/PMC9", 404), ("/api/papers/PMC1/pdf", 404), ("/api/runs", 503)]:
        response = client.get(path)
        assert response.status_code == status
        assert set(response.json()) == {"code", "message"}


def test_token_is_required_when_one_is_set(settings, repository):
    client = TestClient(create_app(settings.model_copy(update={"api_token": _secret("s")}), repository))
    assert client.get("/api/papers").status_code == 401
    assert client.get("/api/papers", headers={"Authorization": "Bearer s"}).status_code == 200


def test_health_reports_what_is_missing(settings, repository):
    body = TestClient(create_app(settings, repository)).get("/api/health").json()
    assert body["ok"] is False
    assert {s["name"]: s["ok"] for s in body["services"]} == {
        "database": True,
        "qdrant": False,
        "neo4j": False,
        "agents": False,
    }


def test_saving_a_paper_again_replaces_it(repository, paper, document, chunk):
    repository.save_paper(paper, document, [chunk])
    assert repository.paper_ids() == ["PMC1"]
    assert repository.chunks("PMC1") == [chunk]
    assert len(repository.elements("PMC1")) == 3


def _secret(value: str):
    from pydantic import SecretStr

    return SecretStr(value)


def test_the_interface_is_served_without_a_token_and_never_hides_the_api(settings, repository, tmp_path):
    site = tmp_path / "dist"
    (site / "assets").mkdir(parents=True)
    (site / "index.html").write_text("<title>MARI</title>")
    (site / "assets" / "pdf.worker.mjs").write_text("export {}")
    settings = settings.model_copy(update={"api_token": _secret("s"), "frontend_dir": site})
    client = TestClient(create_app(settings, repository))
    assert "MARI" in client.get("/").text
    assert "MARI" in client.get("/runs/run-1").text
    worker = client.get("/assets/pdf.worker.mjs")
    assert worker.headers["content-type"].startswith("text/javascript")
    assert client.get("/assets/missing.js").status_code == 404
    assert client.get("/api/papers").status_code == 401
    assert client.get("/api/nothing").status_code == 404
    assert client.get("/%2e%2e/test.db").status_code == 404


def test_graph_search_and_an_unreachable_graph(settings, repository):
    async def find(name: str) -> ResolveEntityOutput:
        if name == "down":
            raise ConnectionError("Neo4j cannot be reached.")
        return ResolveEntityOutput(matches=[])

    client = TestClient(create_app(settings, repository, graph_search=find))
    assert client.get("/api/graph", params={"query": "CheXpert"}).json() == {"matches": []}
    assert client.get("/api/graph", params={"query": "down"}).status_code == 503
    assert client.get("/api/graph").status_code == 422


def test_other_host_names_are_refused_without_a_token(settings, repository):
    client = TestClient(create_app(settings, repository))
    assert client.get("/api/papers", headers={"Host": "127.0.0.1:8000"}).status_code == 200
    assert client.get("/api/papers", headers={"Host": "evil.example"}).status_code == 400
    shared = TestClient(create_app(settings.model_copy(update={"api_token": _secret("s")}), repository))
    headers = {"Host": "my-pc:8000", "Authorization": "Bearer s"}
    assert shared.get("/api/papers", headers=headers).status_code == 200
