"""Embedding, sparse lexical weighting, and cross-encoder reranking client.

Targets a local OpenAI/vLLM-compatible BGE-M3 + BGE-Reranker-v2-M3 endpoint
with deterministic offline fallbacks so tests and disconnected workflows run
without crashing.
"""

from __future__ import annotations

import hashlib
import logging
import math
import re
from collections import Counter
from typing import Any

from thor_lab.config import Settings, get_settings

try:
    import httpx
except ImportError:  # pragma: no cover - optional in bare system python
    httpx = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

VECTOR_DIM: int = 1024

_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+(?:[-'][a-zA-Z0-9_]+)*")
_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "in",
        "into",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "this",
        "to",
        "was",
        "were",
        "will",
        "with",
    }
)


def tokenize_for_retrieval(text: str) -> list[str]:
    """Tokenize text into normalized lowercase retrieval terms."""
    tokens = [tok.lower() for tok in _TOKEN_RE.findall(text)]
    return [tok for tok in tokens if len(tok) > 1 and tok not in _STOPWORDS]


def _feature_hash(feature: str, dim: int = VECTOR_DIM) -> tuple[int, float]:
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    raw = int.from_bytes(digest[:4], "big")
    sign = 1.0 if (digest[4] & 1) == 0 else -1.0
    return raw % dim, sign


def deterministic_fallback_embedding(text: str, dim: int = VECTOR_DIM) -> list[float]:
    """Compute a deterministic L2-normalized hashed n-gram embedding vector."""
    vec = [0.0] * dim
    tokens = tokenize_for_retrieval(text)
    if not tokens:
        raw_tokens = [tok.lower() for tok in _TOKEN_RE.findall(text)]
        tokens = raw_tokens or [text.strip().lower() or "empty"]

    # Word unigrams (weight 2.0)
    for tok in tokens:
        idx, sign = _feature_hash(f"w:{tok}", dim)
        vec[idx] += 2.0 * sign

    # Word bigrams (weight 1.5)
    for i in range(len(tokens) - 1):
        idx, sign = _feature_hash(f"b:{tokens[i]}_{tokens[i + 1]}", dim)
        vec[idx] += 1.5 * sign

    # Character 3-grams and 4-grams for subword/morphology robustness (weight 0.5)
    for tok in tokens:
        padded = f"<{tok}>"
        for n in (3, 4):
            if len(padded) >= n:
                for i in range(len(padded) - n + 1):
                    idx, sign = _feature_hash(f"c{n}:{padded[i : i + n]}", dim)
                    vec[idx] += 0.5 * sign

    norm = math.sqrt(sum(v * v for v in vec))
    if norm > 0.0:
        inv = 1.0 / norm
        return [v * inv for v in vec]
    return vec


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two equal-length dense vectors."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


class EmbedRerankClient:
    """Client for BGE-M3 embeddings, sparse lexical weights, and BGE reranking."""

    def __init__(
        self,
        settings: Settings | None = None,
        timeout: float = 30.0,
        vector_dim: int = VECTOR_DIM,
        offline: bool = False,
    ) -> None:
        self.settings = settings or get_settings()
        self.embed_url = self.settings.embed_url.rstrip("/")
        self.embed_model = self.settings.embed_model
        self.rerank_model = self.settings.rerank_model
        self.timeout = timeout
        self.vector_dim = vector_dim
        self.offline = offline
        self.degraded = offline
        self._warned_embed = False
        self._warned_rerank = False

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts via `{embed_url}/v1/embeddings` with fallback."""
        if not texts:
            return []

        if not self.offline and httpx is not None:
            try:
                url = f"{self.embed_url}/v1/embeddings"
                payload = {"model": self.embed_model, "input": texts}
                with httpx.Client(timeout=self.timeout) as client:
                    resp = client.post(url, json=payload)
                    resp.raise_for_status()
                    body = resp.json()
                data = body.get("data")
                if isinstance(data, list) and len(data) == len(texts):
                    ordered = sorted(data, key=lambda item: item.get("index", 0))
                    vectors = [[float(x) for x in item["embedding"]] for item in ordered]
                    if vectors and vectors[0]:
                        self.vector_dim = len(vectors[0])
                    self.degraded = False
                    return vectors
            except Exception as exc:
                self.degraded = True
                if not self._warned_embed:
                    logger.warning(
                        "Embedding service unavailable at %s (%s); "
                        "using deterministic hashed n-gram fallback.",
                        self.embed_url,
                        exc,
                    )
                    self._warned_embed = True

        self.degraded = True
        return [deterministic_fallback_embedding(text, dim=self.vector_dim) for text in texts]

    def sparse_weights(self, text: str) -> dict[int, float]:
        """Compute lightweight BM25-style sublinear TF sparse vector weights."""
        tokens = tokenize_for_retrieval(text)
        if not tokens:
            return {}

        counts = Counter(tokens)
        k1 = 1.5
        weights: dict[int, float] = {}
        for tok, tf in counts.items():
            # Deterministic 31-bit non-negative index compatible with Qdrant SparseVector
            digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=4).digest()
            idx = int.from_bytes(digest, "big") & 0x7FFFFFFF
            tf_score = (tf * (k1 + 1.0)) / (tf + k1)
            # Mild specificity bonus for longer technical terms
            idf_proxy = 1.0 + math.log1p(min(len(tok), 20) / 4.0)
            score = round(tf_score * idf_proxy, 6)
            weights[idx] = max(weights.get(idx, 0.0), score)
        return weights

    def rerank(
        self,
        query: str,
        documents: list[str],
        top_k: int = 8,
    ) -> list[tuple[int, float]]:
        """Rerank documents via `{embed_url}/v1/rerank` with lexical fallback."""
        if not documents or top_k <= 0:
            return []

        limit = min(top_k, len(documents))

        if not self.offline and httpx is not None:
            try:
                url = f"{self.embed_url}/v1/rerank"
                payload = {
                    "model": self.rerank_model,
                    "query": query,
                    "documents": documents,
                    "top_n": limit,
                }
                with httpx.Client(timeout=self.timeout) as client:
                    resp = client.post(url, json=payload)
                    resp.raise_for_status()
                    body: dict[str, Any] = resp.json()
                parsed = self._parse_rerank_response(body, len(documents))
                if parsed is not None:
                    self.degraded = False
                    parsed.sort(key=lambda pair: (-pair[1], pair[0]))
                    return parsed[:limit]
            except Exception as exc:
                self.degraded = True
                if not self._warned_rerank:
                    logger.warning(
                        "Reranker service unavailable at %s (%s); using lexical overlap fallback.",
                        self.embed_url,
                        exc,
                    )
                    self._warned_rerank = True

        self.degraded = True
        return self._fallback_rerank(query, documents, limit)

    @staticmethod
    def _parse_rerank_response(
        body: dict[str, Any], num_docs: int
    ) -> list[tuple[int, float]] | None:
        items = body.get("results") or body.get("data")
        if isinstance(items, list):
            parsed: list[tuple[int, float]] = []
            for pos, item in enumerate(items):
                if not isinstance(item, dict):
                    continue
                idx = int(item.get("index", pos))
                score = float(item.get("relevance_score", item.get("score", 0.0)))
                if 0 <= idx < num_docs:
                    parsed.append((idx, score))
            return parsed

        scores = body.get("scores")
        if isinstance(scores, list) and len(scores) == num_docs:
            return [(i, float(s)) for i, s in enumerate(scores)]
        return None

    def _fallback_rerank(
        self, query: str, documents: list[str], top_k: int
    ) -> list[tuple[int, float]]:
        q_tokens = tokenize_for_retrieval(query)
        q_set = set(q_tokens)
        q_vec = deterministic_fallback_embedding(query, dim=self.vector_dim)
        q_lower = query.strip().lower()

        scored: list[tuple[int, float]] = []
        for idx, doc in enumerate(documents):
            d_tokens = tokenize_for_retrieval(doc)
            d_set = set(d_tokens)
            overlap = (len(q_set & d_set) / len(q_set)) if q_set else 0.0
            d_vec = deterministic_fallback_embedding(doc, dim=self.vector_dim)
            cos = max(0.0, cosine_similarity(q_vec, d_vec))
            phrase_bonus = 0.15 if q_lower and q_lower in doc.lower() else 0.0
            score = min(1.0, 0.55 * overlap + 0.45 * cos + phrase_bonus)
            scored.append((idx, round(float(score), 6)))

        scored.sort(key=lambda pair: (-pair[1], pair[0]))
        return scored[:top_k]


__all__ = [
    "VECTOR_DIM",
    "EmbedRerankClient",
    "cosine_similarity",
    "deterministic_fallback_embedding",
    "tokenize_for_retrieval",
]
