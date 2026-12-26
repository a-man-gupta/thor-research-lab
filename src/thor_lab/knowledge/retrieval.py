"""Hybrid retrieval pipeline combining Qdrant, BGE-Reranker, Neo4j, and SQL."""

from __future__ import annotations

import asyncio
from typing import Any

from pydantic import BaseModel, Field

from thor_lab.config import Settings, get_settings
from thor_lab.db.repository import LabRepository
from thor_lab.knowledge.embeddings import EmbedRerankClient, tokenize_for_retrieval
from thor_lab.knowledge.neo4j_store import Neo4jKnowledgeGraph
from thor_lab.knowledge.qdrant_store import QdrantKnowledgeStore


class RetrievalBundle(BaseModel):
    """Unified evidence bundle passed into LangGraph research agents."""

    query: str
    passages: list[dict[str, Any]] = Field(default_factory=list)
    graph_relations: list[dict[str, Any]] = Field(default_factory=list)
    prior_experiments: list[dict[str, Any]] = Field(default_factory=list)
    failed_experiments: list[dict[str, Any]] = Field(default_factory=list)
    prior_claims: list[dict[str, Any]] = Field(default_factory=list)


def _lexical_relevance(query_tokens: set[str], text: str) -> float:
    if not query_tokens or not text:
        return 0.0
    doc_tokens = set(tokenize_for_retrieval(text))
    if not doc_tokens:
        return 0.0
    return len(query_tokens & doc_tokens) / len(query_tokens)


class HybridRetriever:
    """End-to-end hybrid retriever across vector, graph, and relational stores."""

    def __init__(
        self,
        settings: Settings | None = None,
        repo: LabRepository | None = None,
        qdrant: QdrantKnowledgeStore | None = None,
        neo4j: Neo4jKnowledgeGraph | None = None,
        embedder: EmbedRerankClient | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.embedder = embedder or EmbedRerankClient(settings=self.settings)
        self.repo = repo or LabRepository(settings=self.settings)
        self.qdrant = qdrant or QdrantKnowledgeStore(settings=self.settings, embedder=self.embedder)
        self.neo4j = neo4j or Neo4jKnowledgeGraph(settings=self.settings)

    def _retrieve_sync(
        self,
        query: str,
        domain: str | None = None,
        top_k: int = 8,
    ) -> RetrievalBundle:
        # 1. Qdrant dense + sparse search (3x overfetch for cross-encoder reranking)
        filters = {"domain": domain} if domain else None
        candidate_k = max(top_k * 3, 12)
        candidates = self.qdrant.search(query=query, top_k=candidate_k, filters=filters)

        # 2. Rerank with BGE-Reranker-v2-M3 (or lexical overlap fallback)
        reranked_passages: list[dict[str, Any]] = []
        if candidates:
            docs = [str(c.get("text", "")) for c in candidates]
            ranked_pairs = self.embedder.rerank(query=query, documents=docs, top_k=top_k)
            for idx, rscore in ranked_pairs:
                passage = dict(candidates[idx])
                passage["rerank_score"] = float(rscore)
                reranked_passages.append(passage)

        # 3. Neo4j 1-2 hop concept / citation / claim neighborhood expansion
        query_tokens = tokenize_for_retrieval(query)
        seed_terms: list[str] = list(dict.fromkeys(query_tokens))
        for p in reranked_passages[:top_k]:
            if p.get("paper_id"):
                seed_terms.append(str(p["paper_id"]))
            if p.get("section"):
                seed_terms.append(str(p["section"]))
            meta_title = (p.get("metadata") or {}).get("title")
            if meta_title:
                seed_terms.append(str(meta_title))
        graph_relations = self.neo4j.expand_neighborhood(
            terms=seed_terms[:20], max_hops=2, limit=25
        )

        # 4. PostgreSQL/SQLite lookup of prior & failed experiments + prior claims
        q_set = set(query_tokens)

        all_experiments = self.repo.list_experiments(limit=50)
        failed_raw = self.repo.list_experiments(only_failed=True, limit=50)
        success_raw = [exp for exp in all_experiments if exp.get("success")]

        def _exp_text(exp: dict[str, Any]) -> str:
            return " ".join(
                [
                    str(exp.get("title", "")),
                    str(exp.get("stdout_tail", "")),
                    str(exp.get("stderr_tail", "")),
                    str(exp.get("params_json", "")),
                    str(exp.get("metrics_json", "")),
                ]
            )

        success_ranked = sorted(
            success_raw,
            key=lambda e: -_lexical_relevance(q_set, _exp_text(e)),
        )[:top_k]

        # Always explicitly surface failed experiments (sorted by query relevance)
        failed_ranked = sorted(
            failed_raw,
            key=lambda e: -_lexical_relevance(q_set, _exp_text(e)),
        )[:top_k]

        all_claims = self.repo.list_claims(limit=100)
        claims_ranked = sorted(
            all_claims,
            key=lambda c: (
                -_lexical_relevance(
                    q_set,
                    f"{c.get('statement', '')} {c.get('critique_notes', '')}",
                ),
                -float(c.get("confidence", 0.0)),
            ),
        )[: max(top_k, 10)]

        return RetrievalBundle(
            query=query,
            passages=reranked_passages,
            graph_relations=graph_relations,
            prior_experiments=success_ranked,
            failed_experiments=failed_ranked,
            prior_claims=claims_ranked,
        )

    async def retrieve(
        self,
        query: str,
        domain: str | None = None,
        top_k: int = 8,
    ) -> RetrievalBundle:
        """Run the hybrid retrieval pipeline asynchronously."""
        return await asyncio.to_thread(self._retrieve_sync, query, domain, top_k)


__all__ = ["HybridRetriever", "RetrievalBundle"]
