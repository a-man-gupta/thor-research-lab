"""Database repository layer for thor-research-lab.

Provides PostgreSQL 16 persistence with automatic SQLite fallback and clean
JSON-serializable CRUD methods for LangGraph agents, daemon, CLI, and FastAPI.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from sqlalchemy import create_engine, desc, event, select, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from thor_lab.config import Settings, get_settings
from thor_lab.db.models import (
    ApprovalRequest,
    Base,
    EpistemicClaim,
    ExperimentRun,
    LoopIteration,
    PaperRecord,
    ResearchMission,
    new_uuid,
    utcnow,
)

logger = logging.getLogger(__name__)


def _enable_sqlite_foreign_keys(dbapi_connection: Any, _connection_record: Any) -> None:
    cursor = dbapi_connection.cursor()
    try:
        cursor.execute("PRAGMA foreign_keys=ON")
    finally:
        cursor.close()


def _build_sqlite_engine(sqlite_url: str) -> Engine:
    kwargs: dict[str, Any] = {
        "future": True,
        "connect_args": {"check_same_thread": False},
    }
    if sqlite_url in ("sqlite:///:memory:", "sqlite://"):
        kwargs["poolclass"] = StaticPool
    engine = create_engine(sqlite_url, **kwargs)
    event.listen(engine, "connect", _enable_sqlite_foreign_keys)
    return engine


def _build_primary_engine(url: str) -> Engine:
    if url.startswith("sqlite"):
        return _build_sqlite_engine(url)
    connect_args: dict[str, Any] = {}
    if url.startswith("postgresql"):
        connect_args["connect_timeout"] = 3
    return create_engine(
        url,
        future=True,
        pool_pre_ping=True,
        connect_args=connect_args,
    )


class LabRepository:
    """Repository wrapping SQLAlchemy 2.0 sessions with SQLite fallback."""

    def __init__(
        self,
        database_url: str | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings: Settings | None = settings
        self.is_fallback_sqlite: bool = False
        self.database_url: str

        if database_url is not None:
            candidate_url = database_url
        else:
            if self.settings is None:
                self.settings = get_settings()
            candidate_url = self.settings.postgres_url

        self.engine = self._connect_with_fallback(candidate_url)
        self.session_factory = sessionmaker(
            bind=self.engine,
            expire_on_commit=False,
        )
        self.init_db()

    def _fallback_sqlite_url(self) -> str:
        if self.settings is None:
            self.settings = get_settings()
        fallback_path: Path = (
            self.settings.sqlite_fallback_path
            if self.settings.sqlite_fallback_path is not None
            else self.settings.thor_data_dir / "thorlab.db"
        )
        fallback_path = Path(fallback_path)
        fallback_path.parent.mkdir(parents=True, exist_ok=True)
        return f"sqlite:///{fallback_path}"

    def _connect_with_fallback(self, candidate_url: str) -> Engine:
        if candidate_url.startswith("sqlite"):
            if candidate_url not in ("sqlite:///:memory:", "sqlite://"):
                raw_path = candidate_url.removeprefix("sqlite:///")
                if raw_path and raw_path != ":memory:":
                    Path(raw_path).parent.mkdir(parents=True, exist_ok=True)
            self.database_url = candidate_url
            return _build_sqlite_engine(candidate_url)

        try:
            engine = _build_primary_engine(candidate_url)
            with engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            self.database_url = candidate_url
            return engine
        except Exception as exc:
            fallback_url = self._fallback_sqlite_url()
            logger.warning(
                "Primary database unreachable (%s); falling back to SQLite at %s",
                exc,
                fallback_url,
            )
            self.is_fallback_sqlite = True
            self.database_url = fallback_url
            return _build_sqlite_engine(fallback_url)

    def init_db(self) -> None:
        """Create all tables if they do not exist."""
        Base.metadata.create_all(self.engine)

    def close(self) -> None:
        """Dispose of the underlying SQLAlchemy engine."""
        self.engine.dispose()

    def status(self) -> dict[str, Any]:
        """Return repository connectivity status."""
        backend = "sqlite" if self.database_url.startswith("sqlite") else "postgresql"
        return {
            "ok": True,
            "backend": backend,
            "degraded": self.is_fallback_sqlite,
        }

    # ------------------------------------------------------------------
    # Missions
    # ------------------------------------------------------------------
    def create_mission(
        self,
        title: str,
        objective: str,
        domain: str = "general",
        max_iterations: int = 10,
        config_json: dict[str, Any] | None = None,
        mission_id: str | None = None,
        status: str = "queued",
    ) -> dict[str, Any]:
        mission = ResearchMission(
            id=mission_id or new_uuid(),
            title=title,
            objective=objective,
            domain=domain,
            status=status,
            config_json=dict(config_json or {}),
            current_iteration=0,
            max_iterations=max_iterations,
        )
        with self.session_factory() as session:
            session.add(mission)
            session.commit()
            session.refresh(mission)
            return mission.to_dict()

    def get_mission(self, mission_id: str) -> dict[str, Any] | None:
        with self.session_factory() as session:
            mission = session.get(ResearchMission, mission_id)
            return mission.to_dict() if mission is not None else None

    def list_missions(self, status: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        stmt = select(ResearchMission)
        if status is not None:
            stmt = stmt.where(ResearchMission.status == status)
        stmt = stmt.order_by(desc(ResearchMission.created_at)).limit(limit)
        with self.session_factory() as session:
            rows = session.scalars(stmt).all()
            return [row.to_dict() for row in rows]

    def update_mission_status(
        self,
        mission_id: str,
        status: str,
        current_iteration: int | None = None,
        final_report_md: str | None = None,
    ) -> dict[str, Any] | None:
        with self.session_factory() as session:
            mission = session.get(ResearchMission, mission_id)
            if mission is None:
                return None
            mission.status = status
            if current_iteration is not None:
                mission.current_iteration = current_iteration
            if final_report_md is not None:
                mission.final_report_md = final_report_md
            mission.updated_at = utcnow()
            session.commit()
            session.refresh(mission)
            return mission.to_dict()

    # ------------------------------------------------------------------
    # Loop Iterations
    # ------------------------------------------------------------------
    def log_iteration(
        self,
        mission_id: str,
        iteration: int,
        node_name: str,
        summary: str,
        state_json: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        entry = LoopIteration(
            mission_id=mission_id,
            iteration=iteration,
            node_name=node_name,
            summary=summary,
            state_json=dict(state_json or {}),
        )
        with self.session_factory() as session:
            session.add(entry)
            session.commit()
            session.refresh(entry)
            return entry.to_dict()

    def list_iterations(self, mission_id: str) -> list[dict[str, Any]]:
        stmt = (
            select(LoopIteration)
            .where(LoopIteration.mission_id == mission_id)
            .order_by(LoopIteration.iteration.asc(), LoopIteration.created_at.asc())
        )
        with self.session_factory() as session:
            rows = session.scalars(stmt).all()
            return [row.to_dict() for row in rows]

    # ------------------------------------------------------------------
    # Experiment Runs
    # ------------------------------------------------------------------
    def record_experiment(
        self,
        mission_id: str,
        *,
        iteration: int = 0,
        title: str = "",
        success: bool = False,
        exit_code: int = 0,
        execution_mode: str = "subprocess",
        duration_sec: float = 0.0,
        code_sha256: str = "",
        git_commit: str | None = None,
        artifact_dir: str = "",
        params_json: dict[str, Any] | None = None,
        metrics_json: dict[str, Any] | None = None,
        stdout_tail: str = "",
        stderr_tail: str = "",
        plot_paths_json: list[str] | None = None,
        run_id: str | None = None,
    ) -> dict[str, Any]:
        exp = ExperimentRun(
            id=run_id or new_uuid(),
            mission_id=mission_id,
            iteration=iteration,
            title=title,
            success=bool(success),
            exit_code=int(exit_code),
            execution_mode=execution_mode,
            duration_sec=float(duration_sec),
            code_sha256=code_sha256,
            git_commit=git_commit,
            artifact_dir=str(artifact_dir),
            params_json=dict(params_json or {}),
            metrics_json=dict(metrics_json or {}),
            stdout_tail=stdout_tail,
            stderr_tail=stderr_tail,
            plot_paths_json=list(plot_paths_json or []),
        )
        with self.session_factory() as session:
            session.add(exp)
            session.commit()
            session.refresh(exp)
            return exp.to_dict()

    def list_experiments(
        self,
        mission_id: str | None = None,
        only_failed: bool = False,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        stmt = select(ExperimentRun)
        if mission_id is not None:
            stmt = stmt.where(ExperimentRun.mission_id == mission_id)
        if only_failed:
            stmt = stmt.where(ExperimentRun.success.is_(False))
        stmt = stmt.order_by(desc(ExperimentRun.created_at)).limit(limit)
        with self.session_factory() as session:
            rows = session.scalars(stmt).all()
            return [row.to_dict() for row in rows]

    # ------------------------------------------------------------------
    # Epistemic Claims
    # ------------------------------------------------------------------
    def record_claim(
        self,
        mission_id: str,
        statement: str,
        status: str = "hypothesis",
        *,
        iteration: int = 0,
        confidence: float = 0.5,
        provenance_json: list[Any] | None = None,
        verified: bool = False,
        critique_notes: str | None = None,
        claim_id: str | None = None,
    ) -> dict[str, Any]:
        claim = EpistemicClaim(
            id=claim_id or new_uuid(),
            mission_id=mission_id,
            iteration=iteration,
            statement=statement,
            status=status,
            confidence=float(confidence),
            provenance_json=list(provenance_json or []),
            verified=bool(verified),
            critique_notes=critique_notes,
        )
        with self.session_factory() as session:
            session.add(claim)
            session.commit()
            session.refresh(claim)
            return claim.to_dict()

    def list_claims(
        self,
        mission_id: str | None = None,
        status: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        stmt = select(EpistemicClaim)
        if mission_id is not None:
            stmt = stmt.where(EpistemicClaim.mission_id == mission_id)
        if status is not None:
            stmt = stmt.where(EpistemicClaim.status == status)
        stmt = stmt.order_by(desc(EpistemicClaim.created_at)).limit(limit)
        with self.session_factory() as session:
            rows = session.scalars(stmt).all()
            return [row.to_dict() for row in rows]

    # ------------------------------------------------------------------
    # Papers
    # ------------------------------------------------------------------
    def upsert_paper(self, paper_dict: dict[str, Any]) -> dict[str, Any]:
        paper_id = str(paper_dict.get("id") or paper_dict.get("canonical_id") or new_uuid())
        title = str(paper_dict.get("title") or paper_id)
        authors = list(
            paper_dict.get("authors_json")
            if paper_dict.get("authors_json") is not None
            else paper_dict.get("authors", [])
        )
        year_val = paper_dict.get("year")
        year = int(year_val) if year_val is not None else None
        venue = paper_dict.get("venue")
        abstract = str(paper_dict.get("abstract") or "")
        source = str(paper_dict.get("source") or "local_pdf")
        pdf_path = str(paper_dict["pdf_path"]) if paper_dict.get("pdf_path") is not None else None
        citations = list(
            paper_dict.get("citations_json")
            if paper_dict.get("citations_json") is not None
            else paper_dict.get("citations", [])
        )

        with self.session_factory() as session:
            existing = session.get(PaperRecord, paper_id)
            if existing is None:
                paper = PaperRecord(
                    id=paper_id,
                    title=title,
                    authors_json=authors,
                    year=year,
                    venue=venue,
                    abstract=abstract,
                    source=source,
                    pdf_path=pdf_path,
                    citations_json=citations,
                )
                session.add(paper)
                session.commit()
                session.refresh(paper)
                return paper.to_dict()

            if title:
                existing.title = title
            if authors:
                existing.authors_json = authors
            if year is not None:
                existing.year = year
            if venue:
                existing.venue = venue
            if abstract and len(abstract) >= len(existing.abstract or ""):
                existing.abstract = abstract
            if source:
                existing.source = source
            if pdf_path:
                existing.pdf_path = pdf_path
            if citations:
                merged = list(dict.fromkeys([*(existing.citations_json or []), *citations]))
                existing.citations_json = merged
            existing.ingested_at = utcnow()
            session.commit()
            session.refresh(existing)
            return existing.to_dict()

    def get_paper(self, paper_id: str) -> dict[str, Any] | None:
        with self.session_factory() as session:
            paper = session.get(PaperRecord, paper_id)
            return paper.to_dict() if paper is not None else None

    def list_papers(self, limit: int = 100) -> list[dict[str, Any]]:
        stmt = select(PaperRecord).order_by(desc(PaperRecord.ingested_at)).limit(limit)
        with self.session_factory() as session:
            rows = session.scalars(stmt).all()
            return [row.to_dict() for row in rows]

    # ------------------------------------------------------------------
    # Approval Requests
    # ------------------------------------------------------------------
    def create_approval(
        self,
        mission_id: str,
        iteration: int,
        action_type: str,
        description: str,
        payload_json: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        req = ApprovalRequest(
            mission_id=mission_id,
            iteration=iteration,
            action_type=action_type,
            description=description,
            payload_json=dict(payload_json or {}),
            decision="pending",
        )
        with self.session_factory() as session:
            session.add(req)
            session.commit()
            session.refresh(req)
            return req.to_dict()

    def list_approvals(
        self,
        mission_id: str | None = None,
        decision: str | None = None,
    ) -> list[dict[str, Any]]:
        stmt = select(ApprovalRequest)
        if mission_id is not None:
            stmt = stmt.where(ApprovalRequest.mission_id == mission_id)
        if decision is not None:
            stmt = stmt.where(ApprovalRequest.decision == decision)
        stmt = stmt.order_by(desc(ApprovalRequest.created_at))
        with self.session_factory() as session:
            rows = session.scalars(stmt).all()
            return [row.to_dict() for row in rows]

    def decide_approval(
        self,
        approval_id: str,
        decision: str,
        reviewer_note: str = "",
    ) -> dict[str, Any] | None:
        with self.session_factory() as session:
            req = session.get(ApprovalRequest, approval_id)
            if req is None:
                return None
            req.decision = decision
            req.reviewer_note = reviewer_note
            req.decided_at = utcnow()
            session.commit()
            session.refresh(req)
            return req.to_dict()


__all__ = ["LabRepository"]
