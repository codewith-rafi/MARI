from __future__ import annotations

from neo4j import AsyncGraphDatabase

from ..config import Settings
from ..db.repository import Repository
from .store import Neo4jGraphStore


def make_graph_store(settings: Settings, repository: Repository) -> Neo4jGraphStore:
    driver = AsyncGraphDatabase.driver(
        settings.neo4j_url,
        auth=(settings.neo4j_user, settings.neo4j_password.get_secret_value()),
        notifications_min_severity="OFF",
    )
    return Neo4jGraphStore(driver, repository.evidence)
