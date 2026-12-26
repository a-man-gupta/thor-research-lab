"""Shared configuration contract for all thor-research-lab components."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

DATA_SUBDIRS: tuple[str, ...] = (
    "models",
    "models/gguf",
    "hf_cache",
    "postgres",
    "qdrant",
    "neo4j",
    "experiments",
    "workspaces",
    "artifacts",
    "literature_cache",
    "benchmarks",
)


class Settings(BaseSettings):
    """Application settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    thor_data_dir: Path = Path("/home/profziad-thor-128gb-devkit/thor-lab-data")
    hf_token: str = ""
    primary_model: str = "nvidia/Qwen3.6-35B-A3B-NVFP4"
    specialist_model: str = "nvidia/OpenReasoning-Nemotron-32B"
    embed_model: str = "BAAI/bge-m3"
    rerank_model: str = "BAAI/bge-reranker-v2-m3"
    router_url: str = "http://127.0.0.1:8080/v1"
    router_port: int = 8080
    vllm_primary_url: str = "http://127.0.0.1:8000"
    specialist_url: str = "http://127.0.0.1:8001"
    embed_url: str = "http://127.0.0.1:8002"
    web_port: int = 8090
    memory_ceiling_gib: float = 98.0
    memory_min_headroom_gib: float = 24.0
    specialist_idle_ttl_sec: int = 900
    postgres_url: str = "postgresql+psycopg://thorlab@127.0.0.1:5432/thorlab"
    sqlite_fallback_path: Path | None = None
    qdrant_url: str = "http://127.0.0.1:6333"
    qdrant_collection: str = "thor_research_passages"
    neo4j_uri: str = "bolt://127.0.0.1:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = ""
    grobid_url: str = "http://127.0.0.1:8070"
    openhands_url: str = "http://127.0.0.1:3000"
    sandbox_image: str = "thor-lab-sandbox:cu130"
    sandbox_timeout_sec: int = 300
    sandbox_memory_limit: str = "16g"
    zotero_dir: Path | None = None
    allow_internet_literature: bool = True

    def ensure_dirs(self) -> None:
        """Create the required data directory hierarchy under `thor_data_dir`."""
        self.thor_data_dir.mkdir(parents=True, exist_ok=True)
        for subdir in DATA_SUBDIRS:
            (self.thor_data_dir / subdir).mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
