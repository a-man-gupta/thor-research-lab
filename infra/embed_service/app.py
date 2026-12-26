"""Self-contained ARM64-native Embedding & Reranking service for thor-research-lab.

Provides:
  - POST /v1/embeddings (OpenAI-compatible) backed by BAAI/bge-m3
  - POST /v1/rerank and POST /rerank backed by BAAI/bge-reranker-v2-m3
  - GET  /health
"""

from __future__ import annotations

import logging
import os
import threading
from typing import Any

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

logger = logging.getLogger("thor_embed_service")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

EMBED_MODEL_NAME = os.getenv("EMBED_MODEL", "BAAI/bge-m3")
RERANK_MODEL_NAME = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-m3")
REQUESTED_DEVICE = os.getenv("EMBED_DEVICE", "cuda")
EAGER_LOAD = os.getenv("EMBED_EAGER_LOAD", "false").lower() in {"1", "true", "yes"}


def _resolve_device() -> str:
    if REQUESTED_DEVICE == "cuda" and torch.cuda.is_available():
        return "cuda"
    if REQUESTED_DEVICE == "cuda":
        logger.warning("CUDA requested but unavailable; falling back to CPU.")
    return "cpu"


class _ModelRegistry:
    """Thread-safe lazy loader for embedding and cross-encoder reranking models."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._embedder: Any = None
        self._reranker: Any = None
        self.device = _resolve_device()

    def get_embedder(self) -> Any:
        if self._embedder is None:
            with self._lock:
                if self._embedder is None:
                    from sentence_transformers import SentenceTransformer

                    logger.info("Loading embedding model %s on %s", EMBED_MODEL_NAME, self.device)
                    model_kwargs = {"torch_dtype": torch.float16} if self.device == "cuda" else {}
                    self._embedder = SentenceTransformer(
                        EMBED_MODEL_NAME,
                        device=self.device,
                        trust_remote_code=True,
                        model_kwargs=model_kwargs,
                    )
        return self._embedder

    def get_reranker(self) -> Any:
        if self._reranker is None:
            with self._lock:
                if self._reranker is None:
                    from sentence_transformers import CrossEncoder

                    logger.info("Loading reranker model %s on %s", RERANK_MODEL_NAME, self.device)
                    automodel_args = {"torch_dtype": torch.float16} if self.device == "cuda" else {}
                    self._reranker = CrossEncoder(
                        RERANK_MODEL_NAME,
                        device=self.device,
                        trust_remote_code=True,
                        automodel_args=automodel_args,
                    )
        return self._reranker

    @property
    def loaded_models(self) -> dict[str, bool]:
        return {
            EMBED_MODEL_NAME: self._embedder is not None,
            RERANK_MODEL_NAME: self._reranker is not None,
        }


registry = _ModelRegistry()

app = FastAPI(title="Thor Lab Embed & Rerank Service", version="0.1.0")


class EmbeddingRequest(BaseModel):
    input: str | list[str]
    model: str = Field(default=EMBED_MODEL_NAME)
    normalize: bool = Field(default=True)


class RerankRequest(BaseModel):
    query: str
    documents: list[str]
    model: str = Field(default=RERANK_MODEL_NAME)
    top_n: int | None = Field(default=None, ge=1)
    return_documents: bool = Field(default=True)


@app.on_event("startup")
def _startup() -> None:
    if EAGER_LOAD:
        registry.get_embedder()
        registry.get_reranker()


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "device": registry.device,
        "embed_model": EMBED_MODEL_NAME,
        "rerank_model": RERANK_MODEL_NAME,
        "loaded": registry.loaded_models,
    }


@app.get("/v1/models")
def list_models() -> dict[str, Any]:
    return {
        "object": "list",
        "data": [
            {"id": EMBED_MODEL_NAME, "object": "model", "owned_by": "thor-lab"},
            {"id": RERANK_MODEL_NAME, "object": "model", "owned_by": "thor-lab"},
        ],
    }


@app.post("/v1/embeddings")
def create_embeddings(req: EmbeddingRequest) -> dict[str, Any]:
    texts = [req.input] if isinstance(req.input, str) else list(req.input)
    if not texts:
        raise HTTPException(status_code=400, detail="input must be non-empty")

    embedder = registry.get_embedder()
    with torch.inference_mode():
        vectors = embedder.encode(
            texts,
            batch_size=32,
            normalize_embeddings=req.normalize,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

    approx_tokens = sum(max(1, len(t.split())) for t in texts)
    data = [
        {
            "object": "embedding",
            "index": idx,
            "embedding": vec.tolist(),
        }
        for idx, vec in enumerate(vectors)
    ]
    return {
        "object": "list",
        "model": req.model or EMBED_MODEL_NAME,
        "data": data,
        "usage": {
            "prompt_tokens": approx_tokens,
            "total_tokens": approx_tokens,
        },
    }


@app.post("/v1/rerank")
@app.post("/rerank")
def rerank_documents(req: RerankRequest) -> dict[str, Any]:
    if not req.documents:
        return {"model": req.model or RERANK_MODEL_NAME, "results": []}

    reranker = registry.get_reranker()
    pairs = [(req.query, doc) for doc in req.documents]
    with torch.inference_mode():
        scores = reranker.predict(pairs, batch_size=32, show_progress_bar=False)

    ranked = sorted(
        enumerate(float(s) for s in scores),
        key=lambda item: item[1],
        reverse=True,
    )
    if req.top_n is not None:
        ranked = ranked[: req.top_n]

    results = []
    for idx, score in ranked:
        entry: dict[str, Any] = {"index": idx, "relevance_score": score}
        if req.return_documents:
            entry["document"] = {"text": req.documents[idx]}
        results.append(entry)

    return {
        "model": req.model or RERANK_MODEL_NAME,
        "results": results,
    }
