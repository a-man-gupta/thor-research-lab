"""Continuous Autonomous Exploration Loop Daemon and async mission event bus."""

from __future__ import annotations

import asyncio
import logging
from collections import defaultdict, deque
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from thor_lab.agents.graph import LLMClient, RouterLLMClient, build_research_graph
from thor_lab.agents.state import make_initial_state
from thor_lab.config import Settings, get_settings

logger = logging.getLogger(__name__)


class MissionSpec(BaseModel):
    """YAML-loadable specification for an autonomous research mission."""

    title: str = Field(..., min_length=1)
    objective: str = Field(..., min_length=1)
    domain: str = Field(default="ml_cs_math")
    max_iterations: int = Field(default=5, ge=1, le=50)
    wall_clock_budget_min: int = Field(default=60, ge=1, le=1440)
    require_approval_for_gpu: bool = Field(default=True)
    require_approval_each_iter: bool = Field(default=False)
    allow_openhands: bool = Field(default=False)
    auto_literature_search: bool = Field(default=True)
    use_gpu: bool = Field(default=False)
    parameters: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: str | Path) -> MissionSpec:
        """Load and validate a MissionSpec from a YAML file."""
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"Mission YAML at {path} must define a mapping.")
        return cls.model_validate(raw)

    def to_config_json(self) -> dict[str, Any]:
        """Serialize mission execution options for LabRepository.config_json."""
        return {
            "wall_clock_budget_min": self.wall_clock_budget_min,
            "require_approval_for_gpu": self.require_approval_for_gpu,
            "require_approval_each_iter": self.require_approval_each_iter,
            "allow_openhands": self.allow_openhands,
            "auto_literature_search": self.auto_literature_search,
            "use_gpu": self.use_gpu,
            "parameters": dict(self.parameters),
        }


class MissionEventBus:
    """In-process async pub/sub bus for streaming live LangGraph mission events."""

    def __init__(self, history_size: int = 200) -> None:
        self._subscribers: dict[str, set[asyncio.Queue[dict[str, Any]]]] = defaultdict(set)
        self._history: dict[str, deque[dict[str, Any]]] = defaultdict(
            lambda: deque(maxlen=history_size)
        )

    async def publish(self, mission_id: str, event: dict[str, Any]) -> None:
        """Publish an event to mission-specific and wildcard subscribers."""
        self._history[mission_id].append(event)
        targets = list(self._subscribers.get(mission_id, ())) + list(self._subscribers.get("*", ()))
        for queue in targets:
            try:
                queue.put_nowait(event)
            except asyncio.QueueFull:
                try:
                    queue.get_nowait()
                    queue.put_nowait(event)
                except asyncio.QueueEmpty:
                    pass

    def recent_events(self, mission_id: str) -> list[dict[str, Any]]:
        """Return buffered recent events for a mission."""
        return list(self._history.get(mission_id, ()))

    async def subscribe(
        self, mission_id: str, *, replay_history: bool = True
    ) -> AsyncIterator[dict[str, Any]]:
        """Yield live events for a mission (optionally replaying recent history first)."""
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=256)
        if replay_history:
            for past in self.recent_events(mission_id):
                await queue.put(past)
        self._subscribers[mission_id].add(queue)
        try:
            while True:
                event = await queue.get()
                yield event
        finally:
            self._subscribers[mission_id].discard(queue)


def _try_default_sandbox(settings: Settings) -> Any:
    from thor_lab.sandbox.runner import SandboxRunner

    return SandboxRunner(settings)


def _try_default_retriever(settings: Settings, repo: Any) -> Any | None:
    try:
        from thor_lab.knowledge.retrieval import HybridRetriever

        try:
            return HybridRetriever(settings=settings, repo=repo)
        except TypeError:
            try:
                return HybridRetriever(settings)
            except TypeError:
                return HybridRetriever()
    except Exception as exc:
        logger.debug("Default HybridRetriever unavailable: %s", exc)
        return None


def _try_default_connectors(settings: Settings) -> Any | None:
    try:
        from thor_lab.knowledge.connectors import LiteratureConnectors

        try:
            return LiteratureConnectors(settings=settings)
        except TypeError:
            return LiteratureConnectors()
    except Exception as exc:
        logger.debug("Default LiteratureConnectors unavailable: %s", exc)
        return None


def _try_default_ingestion(settings: Settings, repo: Any) -> Any | None:
    try:
        from thor_lab.knowledge.ingestion import DocumentIngestionPipeline

        try:
            return DocumentIngestionPipeline(settings=settings, repo=repo)
        except TypeError:
            try:
                return DocumentIngestionPipeline(settings)
            except TypeError:
                return DocumentIngestionPipeline()
    except Exception as exc:
        logger.debug("Default DocumentIngestionPipeline unavailable: %s", exc)
        return None


def _try_default_openhands(settings: Settings) -> Any | None:
    try:
        from thor_lab.sandbox.openhands_adapter import OpenHandsAdapter

        return OpenHandsAdapter(settings)
    except Exception as exc:
        logger.debug("Default OpenHandsAdapter unavailable: %s", exc)
        return None


class AutonomousLoopDaemon:
    """Manages queued research missions, budgets, approvals, and live event streaming."""

    def __init__(
        self,
        settings: Settings | None = None,
        repo: Any | None = None,
        *,
        retriever: Any | None = None,
        sandbox: Any | None = None,
        llm_client: LLMClient | None = None,
        openhands: Any | None = None,
        connectors: Any | None = None,
        ingestion: Any | None = None,
        checkpointer: Any | None = None,
        event_bus: MissionEventBus | None = None,
        poll_interval_sec: float = 1.5,
    ) -> None:
        self.settings = settings or get_settings()
        self.settings.ensure_dirs()
        if repo is None:
            from thor_lab.db.repository import LabRepository

            repo = LabRepository(settings=self.settings)
        self.repo = repo
        self.retriever = retriever
        self.sandbox = sandbox
        self.llm_client: LLMClient = llm_client or RouterLLMClient(self.settings.router_url)
        self.openhands = openhands
        self.connectors = connectors
        self.ingestion = ingestion
        self.checkpointer = checkpointer
        self.event_bus = event_bus or MissionEventBus()
        self.poll_interval_sec = poll_interval_sec

        self._stop_event = asyncio.Event()
        self._active_tasks: dict[str, asyncio.Task[dict[str, Any]]] = {}
        self._paused_missions: set[str] = set()

    def _resolve_dependencies(self) -> tuple[Any, Any | None, Any | None, Any | None, Any | None]:
        sandbox = self.sandbox if self.sandbox is not None else _try_default_sandbox(self.settings)
        retriever = (
            self.retriever
            if self.retriever is not None
            else _try_default_retriever(self.settings, self.repo)
        )
        connectors = (
            self.connectors
            if self.connectors is not None
            else _try_default_connectors(self.settings)
        )
        ingestion = (
            self.ingestion
            if self.ingestion is not None
            else _try_default_ingestion(self.settings, self.repo)
        )
        openhands = (
            self.openhands if self.openhands is not None else _try_default_openhands(self.settings)
        )
        return sandbox, retriever, connectors, ingestion, openhands

    def enqueue_mission(self, spec: MissionSpec) -> dict[str, Any]:
        """Persist a new queued mission from a MissionSpec."""
        return self.repo.create_mission(
            title=spec.title,
            objective=spec.objective,
            domain=spec.domain,
            max_iterations=spec.max_iterations,
            config_json=spec.to_config_json(),
        )

    def pause_mission(self, mission_id: str) -> dict[str, Any] | None:
        """Pause a running or queued mission."""
        self._paused_missions.add(mission_id)
        task = self._active_tasks.get(mission_id)
        if task is not None and not task.done():
            task.cancel()
        return self.repo.update_mission_status(mission_id, "paused")

    def decide_approval(
        self,
        approval_id: str,
        decision: str,
        reviewer_note: str = "",
    ) -> dict[str, Any] | None:
        """Record a human approval decision and requeue the mission if approved."""
        updated = self.repo.decide_approval(
            approval_id, decision=decision, reviewer_note=reviewer_note
        )
        if updated is None:
            return None
        mission_id = updated["mission_id"]
        if decision == "approved":
            self._paused_missions.discard(mission_id)
            self.repo.update_mission_status(mission_id, "queued")
        elif decision == "rejected":
            self.repo.update_mission_status(mission_id, "paused")
        return updated

    def claim_mission_for_run(self, mission_id: str) -> dict[str, Any] | None:
        """Atomically claim a mission for execution if not already running in DB.

        Returns the claimed mission dict when this executor acquires the lock, or
        ``None`` if another executor (e.g. external daemon) already marked it ``running``.
        Raises ``KeyError`` if the mission does not exist.
        """
        session_factory = getattr(self.repo, "session_factory", None)
        if session_factory is not None:
            from sqlalchemy import update

            from thor_lab.db.models import ResearchMission, utcnow

            with session_factory() as session:
                existing = session.get(ResearchMission, mission_id)
                if existing is None:
                    raise KeyError(f"Mission {mission_id!r} not found.")
                stmt = (
                    update(ResearchMission)
                    .where(
                        ResearchMission.id == mission_id,
                        ResearchMission.status != "running",
                    )
                    .values(status="running", updated_at=utcnow())
                )
                result = session.execute(stmt)
                session.commit()
                if (result.rowcount or 0) == 0:
                    return None
                session.expire_all()
                claimed = session.get(ResearchMission, mission_id)
                return claimed.to_dict() if claimed is not None else None

        mission = self.repo.get_mission(mission_id)
        if mission is None:
            raise KeyError(f"Mission {mission_id!r} not found.")
        if mission.get("status") == "running":
            return None
        return self.repo.update_mission_status(mission_id, "running") or mission

    async def run_single_mission(self, mission_id: str) -> dict[str, Any]:
        """Execute a single mission end-to-end (or until human approval / budget stop)."""
        mission = self.claim_mission_for_run(mission_id)
        if mission is None:
            logger.info("Mission %s is already running in another executor; skipping.", mission_id)
            return {"mission_id": mission_id, "status": "running", "skipped": True}

        self._paused_missions.discard(mission_id)
        config = dict(mission.get("config_json") or {})
        budget_min = float(config.get("wall_clock_budget_min", 60))
        budget_sec = max(5.0, budget_min * 60.0)

        sandbox, retriever, connectors, ingestion, openhands = self._resolve_dependencies()

        async def _on_event(event: dict[str, Any]) -> None:
            await self.event_bus.publish(mission_id, event)

        graph = build_research_graph(
            settings=self.settings,
            repo=self.repo,
            retriever=retriever,
            sandbox=sandbox,
            llm_client=self.llm_client,
            openhands=openhands,
            checkpointer=self.checkpointer,
            connectors=connectors,
            ingestion=ingestion,
            event_callback=_on_event,
        )

        initial_state: dict[str, Any] = dict(
            make_initial_state(
                mission_id=mission_id,
                title=mission["title"],
                objective=mission["objective"],
                domain=mission.get("domain", "ml_cs_math"),
                max_iterations=int(mission.get("max_iterations", 5)),
                config=config,
            )
        )
        # Preserve current iteration & hydrate pre-gate state when resuming from an approval gate
        current_iter = int(mission.get("current_iteration") or 0)
        if current_iter >= 1:
            initial_state["iteration"] = current_iter
            existing_approvals = self.repo.list_approvals(mission_id=mission_id)
            approved_req = next(
                (
                    a
                    for a in existing_approvals
                    if int(a.get("iteration", -1)) == current_iter
                    and a.get("decision") == "approved"
                    and isinstance((a.get("payload_json") or {}).get("resume_state"), dict)
                ),
                None,
            )
            if approved_req is not None:
                payload = approved_req.get("payload_json") or {}
                resume_state = dict(payload.get("resume_state") or {})
                for key in (
                    "iteration",
                    "hypotheses",
                    "current_plan",
                    "literature_context",
                    "failed_history",
                    "math_formulation",
                    "critiques",
                    "experiment_results",
                    "verification_results",
                    "use_gpu",
                    "use_openhands",
                ):
                    if key in resume_state:
                        initial_state[key] = resume_state[key]
                initial_state["pending_approval"] = approved_req
                initial_state["resume_at_approval"] = True

        thread_config = {"configurable": {"thread_id": f"mission-{mission_id}"}}

        await self.event_bus.publish(
            mission_id,
            {
                "timestamp": datetime.now(UTC).isoformat(),
                "mission_id": mission_id,
                "iteration": initial_state["iteration"],
                "node": "daemon",
                "event": "mission_started",
                "summary": f"Starting mission '{mission['title']}' (budget={budget_min:.0f}m).",
                "payload": {},
            },
        )

        try:
            final_state = await asyncio.wait_for(
                graph.ainvoke(initial_state, config=thread_config),
                timeout=budget_sec,
            )
        except TimeoutError:
            msg = f"Mission exceeded wall-clock budget of {budget_min:.1f} minutes."
            self.repo.update_mission_status(mission_id, "paused")
            self.repo.log_iteration(mission_id, initial_state["iteration"], "daemon", msg)
            await self.event_bus.publish(
                mission_id,
                {
                    "timestamp": datetime.now(UTC).isoformat(),
                    "mission_id": mission_id,
                    "iteration": initial_state["iteration"],
                    "node": "daemon",
                    "event": "mission_timeout",
                    "summary": msg,
                    "payload": {},
                },
            )
            return {"mission_id": mission_id, "status": "paused", "reason": msg}
        except asyncio.CancelledError:
            self.repo.update_mission_status(mission_id, "paused")
            await self.event_bus.publish(
                mission_id,
                {
                    "timestamp": datetime.now(UTC).isoformat(),
                    "mission_id": mission_id,
                    "iteration": initial_state["iteration"],
                    "node": "daemon",
                    "event": "mission_paused",
                    "summary": "Mission paused by operator.",
                    "payload": {},
                },
            )
            raise
        except Exception as exc:
            logger.exception("Mission %s failed with error: %s", mission_id, exc)
            self.repo.update_mission_status(mission_id, "failed")
            self.repo.log_iteration(
                mission_id, initial_state["iteration"], "daemon", f"Mission failed: {exc}"
            )
            await self.event_bus.publish(
                mission_id,
                {
                    "timestamp": datetime.now(UTC).isoformat(),
                    "mission_id": mission_id,
                    "iteration": initial_state["iteration"],
                    "node": "daemon",
                    "event": "mission_failed",
                    "summary": f"Mission failed: {exc}",
                    "payload": {"error": str(exc)},
                },
            )
            raise

        # Persist report artifact if generated
        final_report = final_state.get("final_report") or ""
        if final_report:
            report_path = Path(self.settings.thor_data_dir) / "artifacts" / mission_id / "report.md"
            report_path.parent.mkdir(parents=True, exist_ok=True)
            if not report_path.exists():
                report_path.write_text(final_report, encoding="utf-8")

        return dict(final_state)

    def start_mission_background(self, mission_id: str) -> asyncio.Task[dict[str, Any]]:
        """Launch a mission as a tracked background asyncio Task."""
        existing = self._active_tasks.get(mission_id)
        if existing is not None and not existing.done():
            return existing
        task = asyncio.create_task(
            self.run_single_mission(mission_id), name=f"mission-{mission_id}"
        )
        self._active_tasks[mission_id] = task
        task.add_done_callback(lambda _t: self._active_tasks.pop(mission_id, None))
        return task

    def stop(self) -> None:
        """Signal the continuous daemon loop to stop gracefully."""
        self._stop_event.set()

    async def serve_forever(self) -> None:
        """Continuously poll LabRepository for queued missions and execute them."""
        self._stop_event.clear()
        logger.info("AutonomousLoopDaemon started (poll=%.1fs).", self.poll_interval_sec)
        while not self._stop_event.is_set():
            try:
                queued = self.repo.list_missions(status="queued", limit=10)
                # Process oldest queued mission first
                for mission in reversed(queued):
                    if self._stop_event.is_set():
                        break
                    mission_id = mission["id"]
                    if mission_id in self._paused_missions:
                        continue
                    try:
                        await self.run_single_mission(mission_id)
                    except asyncio.CancelledError:
                        logger.info("Mission %s cancelled/paused.", mission_id)
                    except Exception as exc:
                        logger.error("Mission %s exited with error: %s", mission_id, exc)
            except Exception as exc:
                logger.warning("Daemon poll error: %s", exc)

            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=self.poll_interval_sec)
            except TimeoutError:
                pass
        logger.info("AutonomousLoopDaemon stopped.")
