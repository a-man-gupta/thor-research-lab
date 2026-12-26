"""SQLAlchemy 2.0 ORM models for thor-research-lab.

Designed to work identically on PostgreSQL 16 and SQLite fallback databases.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

MISSION_DOMAINS: tuple[str, ...] = ("ml_cs_math", "robotics_control", "general")
MISSION_STATUSES: tuple[str, ...] = (
    "queued",
    "running",
    "awaiting_approval",
    "paused",
    "completed",
    "failed",
)
EPISTEMIC_STATUSES: tuple[str, ...] = (
    "established_fact",
    "published_finding",
    "mathematical_deduction",
    "computational_result",
    "hypothesis",
    "speculation",
)
PAPER_SOURCES: tuple[str, ...] = (
    "arxiv",
    "semantic_scholar",
    "openalex",
    "crossref",
    "local_pdf",
    "zotero",
)
APPROVAL_DECISIONS: tuple[str, ...] = ("pending", "approved", "rejected")


def utcnow() -> datetime:
    """Return timezone-aware UTC timestamp."""
    return datetime.now(UTC)


def new_uuid() -> str:
    """Return a canonical UUID4 string."""
    return str(uuid.uuid4())


def _serialize_value(value: Any) -> Any:
    if isinstance(value, datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=UTC)
        return value.isoformat()
    return value


class Base(DeclarativeBase):
    """Base declarative class for all thor-research-lab ORM models."""

    def to_dict(self) -> dict[str, Any]:
        """Serialize column attributes into a JSON-compatible dictionary."""
        return {
            col.name: _serialize_value(getattr(self, col.name)) for col in self.__table__.columns
        }


class ResearchMission(Base):
    """Top-level autonomous research mission tracked across iterations."""

    __tablename__ = "research_missions"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=new_uuid)
    title: Mapped[str] = mapped_column(String(512), nullable=False)
    objective: Mapped[str] = mapped_column(Text, nullable=False)
    domain: Mapped[str] = mapped_column(String(64), nullable=False, default="general")
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="queued", index=True)
    config_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    current_iteration: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    max_iterations: Mapped[int] = mapped_column(Integer, nullable=False, default=10)
    final_report_md: Mapped[str | None] = mapped_column(Text, nullable=True, default=None)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow, onupdate=utcnow
    )

    iterations: Mapped[list[LoopIteration]] = relationship(
        back_populates="mission", cascade="all, delete-orphan"
    )
    experiments: Mapped[list[ExperimentRun]] = relationship(
        back_populates="mission", cascade="all, delete-orphan"
    )
    claims: Mapped[list[EpistemicClaim]] = relationship(
        back_populates="mission", cascade="all, delete-orphan"
    )
    approvals: Mapped[list[ApprovalRequest]] = relationship(
        back_populates="mission", cascade="all, delete-orphan"
    )


class LoopIteration(Base):
    """Audit trail of each LangGraph node execution within a research mission."""

    __tablename__ = "loop_iterations"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=new_uuid)
    mission_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("research_missions.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    iteration: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    node_name: Mapped[str] = mapped_column(String(128), nullable=False)
    summary: Mapped[str] = mapped_column(Text, nullable=False, default="")
    state_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )

    mission: Mapped[ResearchMission] = relationship(back_populates="iterations")


class ExperimentRun(Base):
    """Recorded computational experiment run with provenance and metrics."""

    __tablename__ = "experiment_runs"

    id: Mapped[str] = mapped_column(String(128), primary_key=True, default=new_uuid)
    mission_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("research_missions.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    iteration: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    title: Mapped[str] = mapped_column(String(512), nullable=False, default="")
    success: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, index=True)
    exit_code: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    execution_mode: Mapped[str] = mapped_column(String(64), nullable=False, default="subprocess")
    duration_sec: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    code_sha256: Mapped[str] = mapped_column(String(128), nullable=False, default="")
    git_commit: Mapped[str | None] = mapped_column(String(64), nullable=True, default=None)
    artifact_dir: Mapped[str] = mapped_column(String(1024), nullable=False, default="")
    params_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    metrics_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    stdout_tail: Mapped[str] = mapped_column(Text, nullable=False, default="")
    stderr_tail: Mapped[str] = mapped_column(Text, nullable=False, default="")
    plot_paths_json: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )

    mission: Mapped[ResearchMission] = relationship(back_populates="experiments")


class EpistemicClaim(Base):
    """Structured research claim with explicit epistemic status and provenance."""

    __tablename__ = "epistemic_claims"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=new_uuid)
    mission_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("research_missions.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    iteration: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    statement: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(
        String(64), nullable=False, default="hypothesis", index=True
    )
    confidence: Mapped[float] = mapped_column(Float, nullable=False, default=0.5)
    provenance_json: Mapped[list[Any]] = mapped_column(JSON, nullable=False, default=list)
    verified: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    critique_notes: Mapped[str | None] = mapped_column(Text, nullable=True, default=None)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )

    mission: Mapped[ResearchMission] = relationship(back_populates="claims")


class PaperRecord(Base):
    """Canonical bibliographic metadata for an ingested or discovered paper."""

    __tablename__ = "paper_records"

    id: Mapped[str] = mapped_column(String(256), primary_key=True)
    title: Mapped[str] = mapped_column(String(1024), nullable=False)
    authors_json: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    year: Mapped[int | None] = mapped_column(Integer, nullable=True, default=None)
    venue: Mapped[str | None] = mapped_column(String(512), nullable=True, default=None)
    abstract: Mapped[str] = mapped_column(Text, nullable=False, default="")
    source: Mapped[str] = mapped_column(String(64), nullable=False, default="local_pdf", index=True)
    pdf_path: Mapped[str | None] = mapped_column(String(1024), nullable=True, default=None)
    citations_json: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    ingested_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )


class ApprovalRequest(Base):
    """Human-in-the-loop approval gate for sensitive research actions."""

    __tablename__ = "approval_requests"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=new_uuid)
    mission_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("research_missions.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    iteration: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    action_type: Mapped[str] = mapped_column(String(128), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    payload_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    decision: Mapped[str] = mapped_column(String(32), nullable=False, default="pending", index=True)
    reviewer_note: Mapped[str | None] = mapped_column(Text, nullable=True, default=None)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )
    decided_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True, default=None
    )

    mission: Mapped[ResearchMission] = relationship(back_populates="approvals")


__all__ = [
    "APPROVAL_DECISIONS",
    "Base",
    "EPISTEMIC_STATUSES",
    "MISSION_DOMAINS",
    "MISSION_STATUSES",
    "PAPER_SOURCES",
    "ApprovalRequest",
    "EpistemicClaim",
    "ExperimentRun",
    "LoopIteration",
    "PaperRecord",
    "ResearchMission",
    "new_uuid",
    "utcnow",
]
