"""The knowledge graph in Neo4j. It holds verified edges only, and answers a fixed set of questions.

Relationship types and hop counts are written into the Cypher text because parameters are not allowed there. Both come
from validated enums and integers. Every other value is a parameter.
"""

from __future__ import annotations

import asyncio
import difflib
import json
import logging
import re
from collections import defaultdict
from collections.abc import AsyncIterator, Callable, Iterable, Sequence
from contextlib import asynccontextmanager
from itertools import pairwise
from typing import Any, LiteralString, cast

from neo4j import AsyncDriver, AsyncManagedTransaction, Driver, Query
from neo4j.exceptions import AuthError, ClientError, ServiceUnavailable, SessionExpired, TransientError

from ..contracts.api import GraphView
from ..contracts.evidence import EvidenceRecord
from ..contracts.graph import (
    RESULT_FILTERS,
    EdgeStatus,
    EntityType,
    GraphEdge,
    GraphEntity,
    GraphPath,
    GraphQuery,
    GraphQueryKind,
    RelationType,
)
from ..contracts.mcp_tools import EntityMatch, QueryGraphOutput
from .names import is_mentioned, is_misspelling, is_other_version, name_key, preferred_name

log = logging.getLogger(__name__)

_LABEL = "MariEntity"
_FULLTEXT = "mari_entity_names"
_TIMEOUT_S = 20
_BATCH = 1000
_FANOUT = 300  # edges followed from one node in one hop, least connected neighbours first
_BEAM = 200  # chains kept after each hop
#: Versions and look-alikes are too particular in these types for a near match to be the same thing.
_EXACT_TYPES = frozenset({EntityType.MODEL, EntityType.DATASET, EntityType.METRIC})
_NOT_THE_SAME = 0.5  # the highest score of a match that is only a similar name
_A_SIZE_OF = 0.65
_R = RelationType
_DATASET_USE = f"{_R.TRAINED_ON}|{_R.EVALUATED_ON}"

EvidenceReader = Callable[[Sequence[str]], dict[str, EvidenceRecord]]


class GraphNotReady(ConnectionError):
    """The graph has not been built. Not retryable until someone builds it."""


class GraphUnavailable(ConnectionError):
    """Neo4j did not answer. Worth retrying."""


@asynccontextmanager
async def _neo4j_errors() -> AsyncIterator[None]:
    try:
        yield
    except AuthError as error:
        raise GraphNotReady("Neo4j refused the password. Check MARI_NEO4J_PASSWORD in .env.") from error
    except (ServiceUnavailable, SessionExpired, TransientError) as error:
        raise GraphUnavailable("Neo4j cannot be reached. Is `docker compose up -d` running?") from error
    except ClientError as error:
        if "TransactionTimedOut" in (error.code or ""):
            raise TimeoutError(f"the graph query took longer than {_TIMEOUT_S} seconds") from error
        raise


def _cypher(text: str) -> Query:
    return Query(cast(LiteralString, text), timeout=_TIMEOUT_S)


def _types(relations: Iterable[RelationType] | None) -> str:
    return "|".join(relation.value for relation in (relations or RelationType))


def _entity_row(entity: GraphEntity) -> dict[str, Any]:
    return entity.model_dump(mode="json")


def _edge_row(edge: GraphEdge) -> dict[str, Any]:
    result = edge.result
    return {
        "source": edge.source_id,
        "target": edge.target_id,
        "properties": {
            "edge_id": edge.edge_id,
            "paper_id": edge.paper_id,
            "evidence_ids": edge.evidence_ids,
            "value": result.value if result else None,
            "dataset_id": result.dataset_id if result else None,
            "task_id": result.task_id if result else None,
            "payload": edge.model_dump_json(),
        },
    }


def _entity(node: Any) -> GraphEntity:
    return GraphEntity(
        entity_id=node["entity_id"],
        type=EntityType(node["type"]),
        name=node["name"],
        aliases=node["aliases"],
        paper_ids=node["paper_ids"],
    )


def _edge(relationship: Any) -> GraphEdge:
    return GraphEdge.model_validate(json.loads(relationship["payload"]))


class _Chain:
    """A path that can still grow, with the degree of each node for ranking."""

    __slots__ = ("degrees", "edges", "entities")

    def __init__(self, entities: list[GraphEntity], edges: list[GraphEdge], degrees: list[int]) -> None:
        self.entities, self.edges, self.degrees = entities, edges, degrees

    @property
    def nodes(self) -> tuple[str, ...]:
        return tuple(entity.entity_id for entity in self.entities)

    @property
    def specificity(self) -> int:
        """Passing through a node everything touches, such as the metric 'Accuracy', says little."""
        product = 1
        for degree in self.degrees[1:-1]:
            product *= max(1, degree)
        return product


def _varied(chains: Iterable[_Chain], limit: int) -> list[_Chain]:
    """Best chains first, taking turns between kinds of relationship so that thirty authors cannot hide one dataset."""
    seen: dict[tuple[str, ...], int] = defaultdict(int)
    kinds: dict[tuple[str, ...], list[_Chain]] = defaultdict(list)
    keyed = []
    for chain in sorted(chains, key=lambda c: (c.specificity, c.nodes, [e.edge_id for e in c.edges])):
        repeats = seen[chain.nodes]  # the same nodes joined again by another paper's statement
        seen[chain.nodes] += 1
        keyed.append((repeats, chain))
    for _, chain in sorted(keyed, key=lambda pair: (pair[0], pair[1].specificity)):
        kinds[tuple(edge.type.value for edge in chain.edges)].append(chain)
    picked: list[_Chain] = []
    depth = 0
    while len(picked) < limit and any(len(group) > depth for group in kinds.values()):
        picked += [group[depth] for _, group in sorted(kinds.items()) if len(group) > depth]
        depth += 1
    return picked[:limit]


class Neo4jGraphStore:
    def __init__(self, driver: AsyncDriver, evidence: EvidenceReader) -> None:
        """``evidence`` is normally ``Repository.evidence``: passages live in PostgreSQL, the graph has their ids."""
        self._driver = driver
        self._evidence = evidence
        self._version: str | None = None

    @property
    def graph_version(self) -> str:
        return self._version or "not-loaded"

    async def open(self) -> str:
        async with _neo4j_errors():
            rows = await self._read("MATCH (m:MariGraph) RETURN m.version AS version")
        if not rows:
            raise GraphNotReady("There is no knowledge graph. Build it with: uv run mari index graph")
        self._version = rows[0]["version"]
        return self.graph_version

    async def check(self) -> None:
        """Raise if Neo4j is not running or refuses the password."""
        async with _neo4j_errors():
            await self._driver.verify_connectivity()

    async def close(self) -> None:
        await self._driver.close()

    async def _read(self, cypher: str, **parameters: Any) -> list[Any]:
        async with self._driver.session(default_access_mode="READ") as session:
            result = await session.run(_cypher(cypher), parameters)
            return [record async for record in result]

    # --- Writing ---

    async def _prepare(self) -> None:
        async with self._driver.session() as session:
            for statement in (
                f"CREATE CONSTRAINT mari_entity_id IF NOT EXISTS FOR (n:{_LABEL}) REQUIRE n.entity_id IS UNIQUE",
                f"CREATE FULLTEXT INDEX {_FULLTEXT} IF NOT EXISTS FOR (n:{_LABEL}) ON EACH [n.name, n.aliases]",
                "CALL db.awaitIndexes(60)",
            ):
                await (await session.run(_cypher(statement))).consume()

    async def upsert(self, entities: Sequence[GraphEntity], edges: Sequence[GraphEdge]) -> None:
        """Add to the graph. Edges that are not verified are refused, not skipped, because that would be a bug."""
        await self._store(entities, edges, clear=False)

    async def replace(self, entities: Sequence[GraphEntity], edges: Sequence[GraphEdge], version: str) -> None:
        """Swap the whole graph in one transaction, so a reader never sees half of it."""
        await self._store(entities, edges, clear=True, version=version)
        self._version = version

    async def _store(
        self, entities: Sequence[GraphEntity], edges: Sequence[GraphEdge], clear: bool, version: str | None = None
    ) -> None:
        if any(edge.status is not EdgeStatus.VERIFIED for edge in edges):
            raise ValueError("only verified edges may enter the graph")

        async def write(tx: AsyncManagedTransaction) -> None:
            async def execute(cypher: str, **parameters: Any) -> Any:
                result = await tx.run(cast(LiteralString, cypher), parameters)
                rows = [record async for record in result]
                return rows[0][0] if rows else None

            if clear:
                await execute(f"MATCH (n:{_LABEL}) DETACH DELETE n")
            by_type: dict[EntityType, list[dict[str, Any]]] = defaultdict(list)
            for entity in entities:
                by_type[entity.type].append(_entity_row(entity))
            for type_, rows in by_type.items():
                for start in range(0, len(rows), _BATCH):
                    await execute(
                        f"""UNWIND $rows AS row
                        MERGE (n:{_LABEL} {{entity_id: row.entity_id}})
                        ON CREATE SET n:{type_.value}, n.type = row.type, n.name = row.name, n.aliases = row.aliases,
                                      n.paper_ids = row.paper_ids
                        ON MATCH SET
                          n.aliases = n.aliases + [a IN row.aliases WHERE NOT a IN n.aliases],
                          n.paper_ids = n.paper_ids + [p IN row.paper_ids WHERE NOT p IN n.paper_ids]""",
                        rows=rows[start : start + _BATCH],
                    )
            by_relation: dict[RelationType, list[dict[str, Any]]] = defaultdict(list)
            for edge in edges:
                by_relation[edge.type].append(_edge_row(edge))
            for relation, rows in by_relation.items():
                for start in range(0, len(rows), _BATCH):
                    batch = rows[start : start + _BATCH]
                    written = await execute(
                        f"""UNWIND $rows AS row
                        MATCH (a:{_LABEL} {{entity_id: row.source}}), (b:{_LABEL} {{entity_id: row.target}})
                        MERGE (a)-[r:{relation.value} {{edge_id: row.properties.edge_id}}]->(b)
                        SET r = row.properties
                        RETURN count(r)""",
                        rows=batch,
                    )
                    if written != len(batch):
                        raise ValueError(f"{len(batch) - (written or 0)} {relation.value} edges join unknown entities")
            if version:
                await execute("MERGE (m:MariGraph) SET m.version = $version", version=version)

        async with _neo4j_errors():
            await self._prepare()
            async with self._driver.session() as session:
                await session.execute_write(write)

    # --- Finding entities by name ---

    async def resolve(self, name: str, types: Sequence[EntityType] | None, limit: int) -> list[EntityMatch]:
        """Entities a name could mean, best first. 1.0 means the name, or one of its aliases, is spelled the same.

        A model whose size is given on one side only, such as CheXagent for CheXagent-8B, scores 0.65. The caller sees
        the name that was found. A model, dataset or metric that only resembles the name, such as GPT-4 for GPT-4o,
        scores 0.5 at most.
        """
        wanted = [type_.value for type_ in (types or EntityType)]
        words = re.findall(r"\w+", name)
        if not words:
            return []
        fuzzy = " OR ".join(f"{word}~1" if len(word) > 4 else word for word in (w.lower() for w in words))
        # Names written without a hyphen ('MIMICCXR') have no word in common with the index, so the id is tried too.
        keys = {
            type_.value: [name_key(type_, name), name_key(type_, preferred_name(type_, name))]
            for type_ in (types or EntityType)
        }
        async with _neo4j_errors():
            rows = await self._read(
                f"""CALL {{
                  CALL db.index.fulltext.queryNodes('{_FULLTEXT}', $text, {{limit: 200}}) YIELD node RETURN node
                  UNION
                  MATCH (node:{_LABEL}) WHERE node.type IN $types
                    AND replace(split(node.entity_id, ':')[1], '-', '') IN $keys[node.type] RETURN node
                }}
                WITH DISTINCT node WHERE node.type IN $types
                RETURN node, COUNT {{ (node)--() }} AS degree""",
                text=fuzzy,
                types=wanted,
                keys=keys,
            )
        matches = []
        for row in rows:
            entity = _entity(row["node"])
            matches.append((_similarity(name, entity), row["degree"], entity))
        matches.sort(key=lambda m: (-m[0], -m[1], m[2].entity_id))
        return [EntityMatch(entity=e, score=round(score, 4)) for score, _, e in matches[:limit] if score >= 0.3]

    # --- Following relationships ---

    async def query(self, query: GraphQuery) -> QueryGraphOutput:
        """Run one of the fixed traversals. An entity that does not exist gives no paths, not an error."""
        if self._version is None:
            await self.open()
        answer = {
            GraphQueryKind.NEIGHBOURS: self._neighbours,
            GraphQueryKind.PATHS_BETWEEN: self._paths_between,
            GraphQueryKind.MODELS_ON_DATASET: self._models_on_dataset,
            GraphQueryKind.RESULTS_FOR_METRIC: self._results_for_metric,
            GraphQueryKind.SHARED_DATASETS: self._shared_datasets,
        }[query.kind]
        async with _neo4j_errors():
            chains = await answer(query)
        return await self._output(chains)

    async def _output(self, chains: Sequence[_Chain]) -> QueryGraphOutput:
        paths = [GraphPath(entities=chain.entities, edges=chain.edges) for chain in chains]
        wanted = list(dict.fromkeys(i for path in paths for i in path.evidence_ids))
        found = await asyncio.to_thread(self._evidence, wanted) if wanted else {}
        if missing := [i for i in wanted if i not in found]:
            raise GraphNotReady(f"{len(missing)} evidence records are missing. Build the graph again.")
        return QueryGraphOutput(paths=paths, evidence=[found[i] for i in wanted], graph_version=self.graph_version)

    async def _neighbours(self, query: GraphQuery) -> list[_Chain]:
        """Chains of one to ``max_hops`` steps from each entity, with room kept for the longer ones."""
        starts = await self._read(
            f"MATCH (n:{_LABEL}) WHERE n.entity_id IN $ids RETURN n, COUNT {{ (n)--() }} AS degree",
            ids=query.entity_ids,
        )
        frontier = [_Chain([_entity(row["n"])], [], [row["degree"]]) for row in starts]
        by_hop: list[list[_Chain]] = []
        for _ in range(query.max_hops):
            ends = sorted({chain.nodes[-1] for chain in frontier})
            if not ends:
                break
            rows = await self._read(
                f"""UNWIND $ends AS id
                MATCH (a:{_LABEL} {{entity_id: id}})
                CALL (a) {{
                  MATCH (a)-[r:{_types(query.relations)}]-(b:{_LABEL})
                  RETURN r, b, COUNT {{ (b)--() }} AS degree ORDER BY degree, r.edge_id LIMIT {_FANOUT}
                }}
                RETURN id, r, b, degree""",
                ends=ends,
            )
            steps: dict[str, list[tuple[GraphEdge, GraphEntity, int]]] = defaultdict(list)
            for row in rows:
                steps[row["id"]].append((_edge(row["r"]), _entity(row["b"]), row["degree"]))
            grown = [
                _Chain([*chain.entities, entity], [*chain.edges, edge], [*chain.degrees, degree])
                for chain in frontier
                for edge, entity, degree in steps[chain.nodes[-1]]
                if entity.entity_id not in chain.nodes
            ]
            frontier = _varied(grown, _BEAM)
            by_hop.append(frontier)
        picked: list[_Chain] = []
        for hop, chains in enumerate(by_hop):
            room = (query.limit - len(picked)) / (len(by_hop) - hop)
            picked += chains[: max(1, round(room))] if len(picked) < query.limit else []
        if len(picked) < query.limit:
            taken = {id(chain) for chain in picked}
            picked += [c for chains in by_hop for c in chains if id(c) not in taken][: query.limit - len(picked)]
        return sorted(picked, key=lambda chain: len(chain.edges))

    async def _paths_between(self, query: GraphQuery) -> list[_Chain]:
        """The shortest connections between each pair of entities, least trivial first."""
        chains: list[_Chain] = []
        pairs = [(a, b) for i, a in enumerate(query.entity_ids) for b in query.entity_ids[i + 1 :] if a != b]
        for a, b in pairs:
            rows = await self._read(
                f"""MATCH p = SHORTEST {_BEAM} (a:{_LABEL} {{entity_id: $a}})
                      (()-[:{_types(query.relations)}]-(:{_LABEL})){{1,{int(query.max_hops)}}}
                      (b:{_LABEL} {{entity_id: $b}})
                WITH nodes(p) AS ns, relationships(p) AS rs
                RETURN ns, rs, [n IN ns | COUNT {{ (n)--() }}] AS degrees""",
                a=a,
                b=b,
            )
            found = [
                _Chain([_entity(n) for n in row["ns"]], [_edge(r) for r in row["rs"]], row["degrees"]) for row in rows
            ]
            chains += _varied((c for c in found if len(set(c.nodes)) == len(c.nodes)), query.limit)
        return (
            sorted(chains, key=lambda c: len(c.edges))[: query.limit]
            if len(pairs) == 1
            else _alternate(chains, query.limit)
        )

    async def _models_on_dataset(self, query: GraphQuery) -> list[_Chain]:
        relations = _types(r for r in (query.relations or (_R.EVALUATED_ON, _R.TRAINED_ON)) if r in _DATASET_USE)
        if not relations:
            return []
        rows = await self._read(
            f"""MATCH (m:{_LABEL}:Model)-[r:{relations}]->(d:{_LABEL}:Dataset) WHERE d.entity_id IN $ids
              AND ($papers = [] OR 'paper:' + toLower(r.paper_id) IN $papers)
            RETURN [m, d] AS ns, [r] AS rs, [0, 0] AS degrees ORDER BY m.entity_id, r.edge_id LIMIT 1000""",
            ids=query.entity_ids,
            papers=[i for i in query.entity_ids if i.startswith("paper:")],
        )
        return _varied(_chains(rows), query.limit)

    async def _results_for_metric(self, query: GraphQuery) -> list[_Chain]:
        """Reported values, grouped by dataset. Every other entity in the query narrows the search."""
        ids: dict[str, list[str]] = defaultdict(list)
        for entity_id in query.entity_ids:
            ids[entity_id.split(":", 1)[0]].append(entity_id)
        if not ids["metric"]:
            raise ValueError("results_for_metric needs at least one metric entity")
        if unused := sorted(set(ids) - RESULT_FILTERS):
            raise ValueError(f"results_for_metric cannot be narrowed by {' or '.join(unused)}")
        rows = await self._read(
            f"""MATCH (m:{_LABEL}:Model)-[r:REPORTS_METRIC]->(x:{_LABEL}:Metric)
            WHERE x.entity_id IN $metric
              AND ($paper = [] OR 'paper:' + toLower(r.paper_id) IN $paper)
              AND ($model = [] OR m.entity_id IN $model)
              AND ($dataset = [] OR r.dataset_id IN $dataset)
              AND ($task = [] OR r.task_id IN $task)
            RETURN [m, x] AS ns, [r] AS rs, [0, 0] AS degrees
            ORDER BY r.dataset_id IS NULL, r.dataset_id, x.entity_id, r.value DESC, r.edge_id LIMIT 2000""",
            **{kind: ids[kind] for kind in ("metric", "paper", "model", "dataset", "task")},
        )
        groups: dict[tuple[str | None, str], list[_Chain]] = defaultdict(list)
        for chain in _chains(rows):
            result = chain.edges[0].result
            groups[result.dataset_id if result else None, chain.nodes[-1]].append(chain)
        # Take the best of every dataset before the second best of any, then show each dataset together.
        picked = {id(c) for c in _alternate_groups(list(groups.values()), query.limit)}
        return [chain for group in groups.values() for chain in group if id(chain) in picked]

    async def _shared_datasets(self, query: GraphQuery) -> list[_Chain]:
        """Datasets that every given model or paper uses. A paper uses what it ran its models on."""
        arms: dict[str, dict[str, _Chain]] = {}
        for entity_id in dict.fromkeys(query.entity_ids):
            if entity_id.startswith("paper:"):
                match = f"(a)-[u:{_R.USES_MODEL}]->(m:{_LABEL}:Model)-[r:{_DATASET_USE}]->(d:{_LABEL}:Dataset)"
                where, nodes, edges = "WHERE r.paper_id = u.paper_id", "[a, m, d]", "[u, r]"
            elif entity_id.startswith("model:"):
                match, where = f"(a)-[r:{_DATASET_USE}]->(d:{_LABEL}:Dataset)", ""
                nodes, edges = "[a, d]", "[r]"
            else:
                raise ValueError("shared_datasets compares models or papers")
            rows = await self._read(
                f"""MATCH (a:{_LABEL} {{entity_id: $id}}) MATCH {match} {where}
                RETURN {nodes} AS ns, {edges} AS rs, [n IN {nodes} | 0] AS degrees
                ORDER BY d.entity_id, type(r), r.edge_id LIMIT 1000""",
                id=entity_id,
            )
            best: dict[str, _Chain] = {}
            for chain in _chains(rows):
                best.setdefault(chain.nodes[-1], chain)
            arms[entity_id] = best
        shared = sorted(set.intersection(*(set(arm) for arm in arms.values()))) if len(arms) > 1 else []
        chains = []
        for dataset in shared:
            for left, right in pairwise(arms.values()):
                a, b = left[dataset], right[dataset]
                entities = [*a.entities, *reversed(b.entities[:-1])]
                if len({e.entity_id for e in entities}) == len(entities):
                    chains.append(_Chain(entities, [*a.edges, *reversed(b.edges)], [0] * len(entities)))
                else:  # both papers ran the same model on it: two short arms say so without repeating a node
                    chains += [a, b]
        return chains[: query.limit]


def _chains(rows: Iterable[Any]) -> list[_Chain]:
    return [_Chain([_entity(n) for n in r["ns"]], [_edge(e) for e in r["rs"]], list(r["degrees"])) for r in rows]


def _alternate_groups(groups: Sequence[Sequence[_Chain]], limit: int) -> list[_Chain]:
    longest = max(map(len, groups), default=0)
    return [group[i] for i in range(longest) for group in groups if i < len(group)][:limit]


def _alternate(chains: Sequence[_Chain], limit: int) -> list[_Chain]:
    """Share the limit between pairs of end points."""
    groups: dict[tuple[str, str], list[_Chain]] = defaultdict(list)
    for chain in chains:
        groups[chain.nodes[0], chain.nodes[-1]].append(chain)
    return _alternate_groups(list(groups.values()), limit)


def _is_size_of(name: str, spelling: str) -> bool:
    """'CheXagent-8B' is a size of CheXagent. Two different sizes stay apart."""
    size = re.compile(r"[\s-]*\d+(\.\d+)?\s?[bm]$", re.IGNORECASE)
    first, second = size.sub("", name), size.sub("", spelling)
    return (first != name) != (second != spelling) and name_key(EntityType.MODEL, first) == name_key(
        EntityType.MODEL, second
    )


def _similarity(name: str, entity: GraphEntity) -> float:
    wanted = name_key(entity.type, name)
    synonym = name_key(entity.type, preferred_name(entity.type, name))
    exact = entity.type in _EXACT_TYPES
    best = 0.0
    for spelling in (entity.name, *entity.aliases):
        key = name_key(entity.type, spelling)
        # A paper may shorten LLaMA-2 to LLaMA. That does not make the two the same outside that paper.
        shortened = exact and is_other_version(entity.type, entity.name, spelling)
        if key in (wanted, synonym) and not shortened:
            return 1.0
        if is_mentioned([name], spelling):  # 'ChatFFA' inside the title of the paper about it
            score = 0.7
        else:
            score = 0.95 * difflib.SequenceMatcher(None, wanted, key, autojunk=False).ratio()
        if entity.type is EntityType.MODEL and not shortened and _is_size_of(name, spelling):
            score = _A_SIZE_OF
        elif exact and (shortened or not is_misspelling(name, spelling)):
            score *= _NOT_THE_SAME
        best = max(best, score)
    return best


def read_neighbourhood(driver: Driver, entity_id: str, hops: int, limit: int = 150) -> GraphView:
    """What the interface draws around one entity. Synchronous, because that is what ``create_app(graph=...)`` calls."""
    entities: dict[str, GraphEntity] = {}
    edges: dict[str, GraphEdge] = {}
    with driver.session(default_access_mode="READ") as session:
        first = session.run(_cypher(f"MATCH (n:{_LABEL} {{entity_id: $id}}) RETURN n"), id=entity_id).single()
        if first is None:
            return GraphView(entities=[], edges=[])
        entities[entity_id] = _entity(first["n"])
        frontier = [entity_id]
        for _ in range(hops):
            rows = list(
                session.run(
                    _cypher(
                        f"""MATCH (a:{_LABEL})-[r]-(b:{_LABEL}) WHERE a.entity_id IN $ids
                        RETURN r, b, COUNT {{ (b)--() }} AS degree ORDER BY degree DESC, r.edge_id LIMIT 5000"""
                    ),
                    ids=frontier,
                )
            )
            frontier = []
            for row in rows:
                entity = _entity(row["b"])
                if entity.entity_id not in entities:
                    if len(entities) >= limit:
                        continue
                    entities[entity.entity_id] = entity
                    frontier.append(entity.entity_id)
                edge = _edge(row["r"])
                edges[edge.edge_id] = edge
    return GraphView(entities=list(entities.values()), edges=list(edges.values()))
