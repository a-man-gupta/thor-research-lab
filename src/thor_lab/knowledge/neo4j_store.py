"""Neo4j scientific knowledge graph store with in-memory adjacency fallback."""

from __future__ import annotations

import logging
import re
from collections import deque
from typing import Any

from thor_lab.config import Settings, get_settings

try:
    from neo4j import GraphDatabase
except ImportError:  # pragma: no cover - optional when neo4j driver absent
    GraphDatabase = None  # type: ignore[assignment,misc]

logger = logging.getLogger(__name__)

_SAFE_REL_RE = re.compile(r"[^A-Z0-9_]")


def _sanitize_relation(relation: str) -> str:
    cleaned = _SAFE_REL_RE.sub("_", relation.strip().upper())
    return cleaned or "RELATED_TO"


class Neo4jKnowledgeGraph:
    """Graph store tracking papers, concepts, methods, claims, and citations."""

    def __init__(
        self,
        settings: Settings | None = None,
        force_memory: bool = False,
    ) -> None:
        self.settings = settings or get_settings()
        self.neo4j_uri = self.settings.neo4j_uri
        self.neo4j_user = self.settings.neo4j_user
        self.neo4j_password = self.settings.neo4j_password
        self.degraded: bool = False
        self._driver: Any = None

        # In-memory fallback graph: key -> node dict; edges keyed by (src, rel, dst)
        self._nodes: dict[str, dict[str, Any]] = {}
        self._edges: dict[tuple[str, str, str], dict[str, Any]] = {}
        self._adj: dict[str, set[tuple[str, str, str]]] = {}

        if force_memory or GraphDatabase is None:
            self.degraded = True
            if not force_memory:
                logger.warning("neo4j driver not installed; using in-memory graph fallback.")
            return

        self._connect()

    def _connect(self) -> None:
        try:
            driver = GraphDatabase.driver(
                self.neo4j_uri,
                auth=(self.neo4j_user, self.neo4j_password),
                connection_timeout=3.0,
            )
            driver.verify_connectivity()
            self._driver = driver
            self.degraded = False
        except Exception as exc:
            logger.warning(
                "Neo4j unreachable at %s (%s); activating in-memory graph fallback.",
                self.neo4j_uri,
                exc,
            )
            self._driver = None
            self.degraded = True

    def close(self) -> None:
        """Close the Neo4j driver if open."""
        if self._driver is not None:
            try:
                self._driver.close()
            finally:
                self._driver = None

    def status(self) -> dict[str, Any]:
        """Return graph store health status."""
        return {
            "backend": "memory" if self.degraded else "neo4j",
            "degraded": self.degraded,
            "memory_nodes": len(self._nodes),
            "memory_edges": len(self._edges),
        }

    # ------------------------------------------------------------------
    # Internal memory helpers
    # ------------------------------------------------------------------
    def _mem_upsert_node(self, node_id: str, label: str, name: str, **props: Any) -> None:
        existing = self._nodes.get(node_id, {})
        merged = {
            **existing,
            **{k: v for k, v in props.items() if v is not None},
            "id": node_id,
            "label": label,
            "name": name or existing.get("name") or node_id,
        }
        self._nodes[node_id] = merged
        self._adj.setdefault(node_id, set())

    def _mem_upsert_edge(self, src_id: str, relation: str, dst_id: str) -> None:
        key = (src_id, relation, dst_id)
        if key not in self._edges:
            self._edges[key] = {
                "source_id": src_id,
                "relation": relation,
                "target_id": dst_id,
            }
        self._adj.setdefault(src_id, set()).add(key)
        self._adj.setdefault(dst_id, set()).add(key)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def upsert_paper_graph(
        self,
        paper_id: str,
        title: str,
        year: int | None = None,
        concepts: list[str] | None = None,
        methods: list[str] | None = None,
        citations: list[str] | None = None,
    ) -> None:
        """Upsert a paper node along with its concepts, methods, and citations."""
        clean_concepts = [c.strip() for c in (concepts or []) if c and c.strip()]
        clean_methods = [m.strip() for m in (methods or []) if m and m.strip()]
        clean_citations = [c.strip() for c in (citations or []) if c and c.strip()]

        if not self.degraded and self._driver is not None:
            try:
                with self._driver.session() as session:
                    session.run(
                        """
                        MERGE (p:Paper {id: $paper_id})
                        SET p.title = $title, p.name = $title, p.year = $year
                        WITH p
                        UNWIND $concepts AS cname
                        MERGE (c:Concept {id: 'concept:' + toLower(cname)})
                        SET c.name = cname
                        MERGE (p)-[:DISCUSSES]->(c)
                        """,
                        paper_id=paper_id,
                        title=title,
                        year=year,
                        concepts=clean_concepts,
                    )
                    if clean_methods:
                        session.run(
                            """
                            MATCH (p:Paper {id: $paper_id})
                            UNWIND $methods AS mname
                            MERGE (m:Method {id: 'method:' + toLower(mname)})
                            SET m.name = mname
                            MERGE (p)-[:USES_METHOD]->(m)
                            """,
                            paper_id=paper_id,
                            methods=clean_methods,
                        )
                    if clean_citations:
                        session.run(
                            """
                            MATCH (p:Paper {id: $paper_id})
                            UNWIND $citations AS cid
                            MERGE (cited:Paper {id: cid})
                            ON CREATE SET cited.name = cid, cited.title = cid
                            MERGE (p)-[:CITES]->(cited)
                            """,
                            paper_id=paper_id,
                            citations=clean_citations,
                        )
                return
            except Exception as exc:
                logger.warning(
                    "Neo4j upsert_paper_graph failed (%s); switching to memory fallback.",
                    exc,
                )
                self.degraded = True

        self._mem_upsert_node(paper_id, "Paper", title, title=title, year=year)
        for cname in clean_concepts:
            cid = f"concept:{cname.lower()}"
            self._mem_upsert_node(cid, "Concept", cname)
            self._mem_upsert_edge(paper_id, "DISCUSSES", cid)
        for mname in clean_methods:
            mid = f"method:{mname.lower()}"
            self._mem_upsert_node(mid, "Method", mname)
            self._mem_upsert_edge(paper_id, "USES_METHOD", mid)
        for cited_id in clean_citations:
            if cited_id not in self._nodes:
                self._mem_upsert_node(cited_id, "Paper", cited_id, title=cited_id)
            self._mem_upsert_edge(paper_id, "CITES", cited_id)

    def upsert_claim_edge(
        self,
        claim_id: str,
        statement: str,
        status: str,
        mission_id: str,
        experiment_id: str | None = None,
        paper_ids: list[str] | None = None,
        relation: str = "VERIFIED_BY",
    ) -> None:
        """Upsert an epistemic claim linked to its mission, experiments, and papers."""
        rel_name = _sanitize_relation(relation)
        clean_papers = [p.strip() for p in (paper_ids or []) if p and p.strip()]

        if not self.degraded and self._driver is not None:
            try:
                with self._driver.session() as session:
                    session.run(
                        """
                        MERGE (m:Mission {id: $mission_id})
                        ON CREATE SET m.name = $mission_id
                        MERGE (c:Claim {id: $claim_id})
                        SET c.statement = $statement,
                            c.name = $statement,
                            c.status = $status,
                            c.mission_id = $mission_id
                        MERGE (m)-[:PRODUCED_CLAIM]->(c)
                        """,
                        mission_id=mission_id,
                        claim_id=claim_id,
                        statement=statement,
                        status=status,
                    )
                    if experiment_id:
                        session.run(
                            f"""
                            MATCH (c:Claim {{id: $claim_id}})
                            MERGE (e:Experiment {{id: $experiment_id}})
                            ON CREATE SET e.name = $experiment_id
                            MERGE (c)-[:{rel_name}]->(e)
                            """,
                            claim_id=claim_id,
                            experiment_id=experiment_id,
                        )
                    if clean_papers:
                        session.run(
                            """
                            MATCH (c:Claim {id: $claim_id})
                            UNWIND $paper_ids AS pid
                            MERGE (p:Paper {id: pid})
                            ON CREATE SET p.name = pid, p.title = pid
                            MERGE (c)-[:SUPPORTED_BY]->(p)
                            """,
                            claim_id=claim_id,
                            paper_ids=clean_papers,
                        )
                return
            except Exception as exc:
                logger.warning(
                    "Neo4j upsert_claim_edge failed (%s); switching to memory fallback.",
                    exc,
                )
                self.degraded = True

        self._mem_upsert_node(mission_id, "Mission", mission_id)
        self._mem_upsert_node(
            claim_id,
            "Claim",
            statement,
            statement=statement,
            status=status,
            mission_id=mission_id,
        )
        self._mem_upsert_edge(mission_id, "PRODUCED_CLAIM", claim_id)
        if experiment_id:
            self._mem_upsert_node(experiment_id, "Experiment", experiment_id)
            self._mem_upsert_edge(claim_id, rel_name, experiment_id)
        for pid in clean_papers:
            if pid not in self._nodes:
                self._mem_upsert_node(pid, "Paper", pid, title=pid)
            self._mem_upsert_edge(claim_id, "SUPPORTED_BY", pid)

    def expand_neighborhood(
        self,
        terms: list[str],
        max_hops: int = 2,
        limit: int = 25,
    ) -> list[dict[str, Any]]:
        """Expand 1..`max_hops` graph relations around seed terms/IDs."""
        clean_terms = [t.strip().lower() for t in terms if t and t.strip()]
        if not clean_terms or limit <= 0:
            return []

        hops = max(1, min(int(max_hops), 3))

        if not self.degraded and self._driver is not None:
            try:
                cypher = f"""
                MATCH (seed)
                WHERE ANY(term IN $terms WHERE
                    toLower(coalesce(seed.id, '')) CONTAINS term
                    OR toLower(coalesce(seed.name, '')) CONTAINS term
                    OR toLower(coalesce(seed.title, '')) CONTAINS term
                    OR toLower(coalesce(seed.statement, '')) CONTAINS term
                )
                MATCH path = (seed)-[r*1..{hops}]-(nbr)
                UNWIND relationships(path) AS rel
                WITH DISTINCT rel, length(path) AS dist
                RETURN startNode(rel).id AS source_id,
                       head(labels(startNode(rel))) AS source_label,
                       coalesce(
                           startNode(rel).name, startNode(rel).title, startNode(rel).id
                       ) AS source_name,
                       type(rel) AS relation,
                       endNode(rel).id AS target_id,
                       head(labels(endNode(rel))) AS target_label,
                       coalesce(
                           endNode(rel).name, endNode(rel).title, endNode(rel).id
                       ) AS target_name,
                       min(dist) AS hops
                ORDER BY hops ASC
                LIMIT $limit
                """
                with self._driver.session() as session:
                    records = session.run(cypher, terms=clean_terms, limit=limit)
                    return [dict(rec) for rec in records]
            except Exception as exc:
                logger.warning(
                    "Neo4j expand_neighborhood failed (%s); falling back to memory graph.",
                    exc,
                )
                self.degraded = True

        return self._expand_memory(clean_terms, max_hops=hops, limit=limit)

    def _expand_memory(
        self,
        clean_terms: list[str],
        max_hops: int,
        limit: int,
    ) -> list[dict[str, Any]]:
        seeds: list[str] = []
        for node_id, node in self._nodes.items():
            haystack = " ".join(
                str(node.get(field, "") or "") for field in ("id", "name", "title", "statement")
            ).lower()
            if any(term in haystack for term in clean_terms):
                seeds.append(node_id)

        if not seeds:
            return []

        visited_nodes: dict[str, int] = {seed: 0 for seed in seeds}
        queue: deque[tuple[str, int]] = deque((seed, 0) for seed in seeds)
        seen_edges: dict[tuple[str, str, str], int] = {}

        while queue:
            current, depth = queue.popleft()
            if depth >= max_hops:
                continue
            for edge_key in self._adj.get(current, ()):
                src_id, _rel, dst_id = edge_key
                next_depth = depth + 1
                if edge_key not in seen_edges or next_depth < seen_edges[edge_key]:
                    seen_edges[edge_key] = next_depth
                neighbor = dst_id if src_id == current else src_id
                if neighbor not in visited_nodes or next_depth < visited_nodes[neighbor]:
                    visited_nodes[neighbor] = next_depth
                    queue.append((neighbor, next_depth))

        ordered = sorted(seen_edges.items(), key=lambda item: (item[1], item[0]))
        results: list[dict[str, Any]] = []
        for (src_id, rel, dst_id), hop_dist in ordered[:limit]:
            src = self._nodes.get(src_id, {"id": src_id, "label": "Node", "name": src_id})
            dst = self._nodes.get(dst_id, {"id": dst_id, "label": "Node", "name": dst_id})
            results.append(
                {
                    "source_id": src_id,
                    "source_label": src.get("label", "Node"),
                    "source_name": src.get("name", src_id),
                    "relation": rel,
                    "target_id": dst_id,
                    "target_label": dst.get("label", "Node"),
                    "target_name": dst.get("name", dst_id),
                    "hops": hop_dist,
                }
            )
        return results


__all__ = ["Neo4jKnowledgeGraph"]
