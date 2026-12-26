"""Hybrid dense + sparse vector store backed by Qdrant with memory fallback."""

from __future__ import annotations

import logging
import uuid
from typing import Any

from pydantic import BaseModel, Field

from thor_lab.config import Settings, get_settings
from thor_lab.knowledge.embeddings import (
    VECTOR_DIM,
    EmbedRerankClient,
    cosine_similarity,
)

try:
    from qdrant_client import QdrantClient
    from qdrant_client.http import models as qmodels
except ImportError:  # pragma: no cover - optional when qdrant-client absent
    QdrantClient = None  # type: ignore[assignment,misc]
    qmodels = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

_POINT_ID_NAMESPACE = uuid.UUID("7f3b9a84-21c5-4d9f-96e7-0e98a1122b33")


def _to_qdrant_point_id(passage_id: str) -> str:
    """Convert any string passage id into a deterministic UUID for Qdrant."""
    try:
        return str(uuid.UUID(passage_id))
    except (ValueError, AttributeError):
        return str(uuid.uuid5(_POINT_ID_NAMESPACE, str(passage_id)))


def _sparse_dot(a: dict[int, float], b: dict[int, float]) -> float:
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    return sum(weight * b[idx] for idx, weight in a.items() if idx in b)


class Passage(BaseModel):
    """Chunked scientific passage indexed into hybrid vector memory."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    text: str
    paper_id: str | None = None
    mission_id: str | None = None
    section: str = ""
    domain: str = "general"
    metadata: dict[str, Any] = Field(default_factory=dict)


class QdrantKnowledgeStore:
    """Hybrid dense + sparse passage store with graceful in-memory fallback."""

    def __init__(
        self,
        settings: Settings | None = None,
        embedder: EmbedRerankClient | None = None,
        force_memory: bool = False,
        vector_dim: int = VECTOR_DIM,
    ) -> None:
        self.settings = settings or get_settings()
        self.collection_name = self.settings.qdrant_collection
        self.qdrant_url = self.settings.qdrant_url
        self.embedder = embedder or EmbedRerankClient(settings=self.settings, offline=force_memory)
        self.vector_dim = vector_dim
        self.degraded: bool = False
        self._client: Any = None
        self._memory_points: dict[str, dict[str, Any]] = {}

        if force_memory or QdrantClient is None:
            self.degraded = True
            if not force_memory:
                logger.warning(
                    "qdrant-client not installed; using in-memory vector store fallback."
                )
            return

        self._connect_and_ensure_collection()

    def _connect_and_ensure_collection(self) -> None:
        try:
            client = QdrantClient(url=self.qdrant_url, timeout=5.0)
            collections = client.get_collections()
            existing = {c.name for c in collections.collections}
            if self.collection_name not in existing:
                client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config={
                        "dense": qmodels.VectorParams(
                            size=self.vector_dim,
                            distance=qmodels.Distance.COSINE,
                        )
                    },
                    sparse_vectors_config={
                        "sparse": qmodels.SparseVectorParams(),
                    },
                )
            self._client = client
            self.degraded = False
        except Exception as exc:
            logger.warning(
                "Qdrant unreachable at %s (%s); activating in-memory fallback (degraded=True).",
                self.qdrant_url,
                exc,
            )
            self._client = None
            self.degraded = True

    def status(self) -> dict[str, Any]:
        """Return store health status, explicitly tagging `degraded` when offline."""
        count = len(self._memory_points)
        if not self.degraded and self._client is not None:
            try:
                info = self._client.get_collection(self.collection_name)
                count = int(getattr(info, "points_count", 0) or 0)
            except Exception:
                self.degraded = True
        return {
            "backend": "memory" if self.degraded else "qdrant",
            "collection": self.collection_name,
            "degraded": self.degraded,
            "count": count,
        }

    def upsert_passages(self, passages: list[Passage]) -> int:
        """Embed and upsert passages into Qdrant or in-memory fallback."""
        if not passages:
            return 0

        texts = [p.text for p in passages]
        dense_vectors = self.embedder.embed(texts)
        sparse_vectors = [self.embedder.sparse_weights(t) for t in texts]

        if not self.degraded and self._client is not None and qmodels is not None:
            try:
                points = []
                for passage, dense, sparse in zip(
                    passages, dense_vectors, sparse_vectors, strict=True
                ):
                    payload = {
                        "id": passage.id,
                        "text": passage.text,
                        "paper_id": passage.paper_id,
                        "mission_id": passage.mission_id,
                        "section": passage.section,
                        "domain": passage.domain,
                        "metadata": passage.metadata,
                    }
                    sparse_indices = list(sparse.keys())
                    sparse_values = [float(sparse[k]) for k in sparse_indices]
                    points.append(
                        qmodels.PointStruct(
                            id=_to_qdrant_point_id(passage.id),
                            vector={
                                "dense": dense,
                                "sparse": qmodels.SparseVector(
                                    indices=sparse_indices,
                                    values=sparse_values,
                                ),
                            },
                            payload=payload,
                        )
                    )
                self._client.upsert(
                    collection_name=self.collection_name,
                    points=points,
                    wait=True,
                )
                return len(points)
            except Exception as exc:
                logger.warning(
                    "Qdrant upsert failed (%s); falling back to in-memory store.",
                    exc,
                )
                self.degraded = True

        for passage, dense, sparse in zip(passages, dense_vectors, sparse_vectors, strict=True):
            self._memory_points[passage.id] = {
                "id": passage.id,
                "text": passage.text,
                "paper_id": passage.paper_id,
                "mission_id": passage.mission_id,
                "section": passage.section,
                "domain": passage.domain,
                "metadata": dict(passage.metadata),
                "dense": dense,
                "sparse": sparse,
            }
        return len(passages)

    def search(
        self,
        query: str,
        top_k: int = 20,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Run hybrid dense + sparse retrieval with RRF fusion."""
        if not query.strip() or top_k <= 0:
            return []

        active_filters = {k: v for k, v in (filters or {}).items() if v is not None}
        dense_query = self.embedder.embed([query])[0]
        sparse_query = self.embedder.sparse_weights(query)

        if not self.degraded and self._client is not None and qmodels is not None:
            try:
                return self._search_qdrant(
                    dense_query=dense_query,
                    sparse_query=sparse_query,
                    top_k=top_k,
                    filters=active_filters,
                )
            except Exception as exc:
                logger.warning(
                    "Qdrant search failed (%s); falling back to in-memory search.",
                    exc,
                )
                self.degraded = True

        return self._search_memory(
            dense_query=dense_query,
            sparse_query=sparse_query,
            top_k=top_k,
            filters=active_filters,
        )

    def _build_qdrant_filter(self, filters: dict[str, Any]) -> Any:
        if not filters or qmodels is None:
            return None
        conditions = []
        for key, value in filters.items():
            if isinstance(value, (list, tuple, set)):
                conditions.append(
                    qmodels.FieldCondition(
                        key=key,
                        match=qmodels.MatchAny(any=list(value)),
                    )
                )
            else:
                conditions.append(
                    qmodels.FieldCondition(
                        key=key,
                        match=qmodels.MatchValue(value=value),
                    )
                )
        return qmodels.Filter(must=conditions)

    def _search_qdrant(
        self,
        dense_query: list[float],
        sparse_query: dict[int, float],
        top_k: int,
        filters: dict[str, Any],
    ) -> list[dict[str, Any]]:
        q_filter = self._build_qdrant_filter(filters)
        prefetch_limit = max(top_k * 2, 20)

        prefetches = [
            qmodels.Prefetch(
                query=dense_query,
                using="dense",
                filter=q_filter,
                limit=prefetch_limit,
            )
        ]
        if sparse_query:
            indices = list(sparse_query.keys())
            values = [float(sparse_query[k]) for k in indices]
            prefetches.append(
                qmodels.Prefetch(
                    query=qmodels.SparseVector(indices=indices, values=values),
                    using="sparse",
                    filter=q_filter,
                    limit=prefetch_limit,
                )
            )

        response = self._client.query_points(
            collection_name=self.collection_name,
            prefetch=prefetches,
            query=qmodels.FusionQuery(fusion=qmodels.Fusion.RRF),
            query_filter=q_filter,
            limit=top_k,
            with_payload=True,
        )

        results: list[dict[str, Any]] = []
        for point in getattr(response, "points", []):
            payload = dict(point.payload or {})
            results.append(
                {
                    "id": str(payload.get("id", point.id)),
                    "text": str(payload.get("text", "")),
                    "paper_id": payload.get("paper_id"),
                    "mission_id": payload.get("mission_id"),
                    "section": str(payload.get("section", "")),
                    "domain": str(payload.get("domain", "general")),
                    "metadata": dict(payload.get("metadata") or {}),
                    "score": float(point.score or 0.0),
                    "degraded": False,
                }
            )
        return results

    def _matches_filters(self, record: dict[str, Any], filters: dict[str, Any]) -> bool:
        for key, expected in filters.items():
            actual = record.get(key)
            if actual is None and isinstance(record.get("metadata"), dict):
                actual = record["metadata"].get(key)
            if isinstance(expected, (list, tuple, set)):
                if actual not in expected:
                    return False
            elif actual != expected:
                return False
        return True

    def _search_memory(
        self,
        dense_query: list[float],
        sparse_query: dict[int, float],
        top_k: int,
        filters: dict[str, Any],
    ) -> list[dict[str, Any]]:
        candidates = [
            rec for rec in self._memory_points.values() if self._matches_filters(rec, filters)
        ]
        if not candidates:
            return []

        dense_scored = [
            (rec["id"], cosine_similarity(dense_query, rec["dense"])) for rec in candidates
        ]
        sparse_scored = [
            (rec["id"], _sparse_dot(sparse_query, rec["sparse"])) for rec in candidates
        ]

        dense_scored.sort(key=lambda item: -item[1])
        sparse_scored.sort(key=lambda item: -item[1])

        rrf_k = 60.0
        rrf_scores: dict[str, float] = {}
        dense_map = dict(dense_scored)
        sparse_map = dict(sparse_scored)

        for rank, (pid, score) in enumerate(dense_scored, start=1):
            if score > 0.0 or len(candidates) <= top_k:
                rrf_scores[pid] = rrf_scores.get(pid, 0.0) + 1.0 / (rrf_k + rank)
        for rank, (pid, score) in enumerate(sparse_scored, start=1):
            if score > 0.0:
                rrf_scores[pid] = rrf_scores.get(pid, 0.0) + 1.0 / (rrf_k + rank)

        ordered_ids = sorted(
            rrf_scores.keys(),
            key=lambda pid: (
                -rrf_scores[pid],
                -(dense_map.get(pid, 0.0) + 0.1 * sparse_map.get(pid, 0.0)),
            ),
        )[:top_k]

        results: list[dict[str, Any]] = []
        for pid in ordered_ids:
            rec = self._memory_points[pid]
            results.append(
                {
                    "id": rec["id"],
                    "text": rec["text"],
                    "paper_id": rec["paper_id"],
                    "mission_id": rec["mission_id"],
                    "section": rec["section"],
                    "domain": rec["domain"],
                    "metadata": dict(rec["metadata"]),
                    "score": round(float(rrf_scores[pid]), 6),
                    "degraded": True,
                }
            )
        return results


__all__ = ["Passage", "QdrantKnowledgeStore"]
