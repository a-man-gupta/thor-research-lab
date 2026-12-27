"""FastAPI Research Console backend for Thor Research Lab."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import subprocess
from pathlib import Path
from typing import Any, Literal

import httpx
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from thor_lab.agents.loop_daemon import AutonomousLoopDaemon, MissionEventBus, MissionSpec
from thor_lab.config import Settings, get_settings
from thor_lab.db.repository import LabRepository

logger = logging.getLogger(__name__)

_SAFE_SEGMENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,160}$")
_ALLOWED_ARTIFACT_EXTS = frozenset(
    {".png", ".jpg", ".jpeg", ".svg", ".webp", ".pdf", ".json", ".csv", ".md", ".txt"}
)


class MissionCreateRequest(BaseModel):
    """Payload for creating a new autonomous research mission."""

    title: str = Field(..., min_length=1, max_length=512)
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
    run_now: bool = Field(default=False)


class ApprovalDecisionRequest(BaseModel):
    """Payload for approving or rejecting a pending human approval gate."""

    decision: Literal["approved", "rejected"]
    reviewer_note: str = Field(default="")
    auto_resume: bool = Field(default=False)


def _read_proc_meminfo(settings: Settings) -> dict[str, Any]:
    """Read Linux /proc/meminfo for Thor unified RAM telemetry."""
    info: dict[str, int] = {}
    meminfo_path = Path("/proc/meminfo")
    if meminfo_path.exists():
        for line in meminfo_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.split(":")
            if len(parts) != 2:
                continue
            key = parts[0].strip()
            tokens = parts[1].strip().split()
            if tokens and tokens[0].isdigit():
                info[key] = int(tokens[0])  # KiB

    total_kib = info.get("MemTotal", 0)
    avail_kib = info.get("MemAvailable", info.get("MemFree", 0))
    used_kib = max(0, total_kib - avail_kib)
    kib_to_gib = 1024.0 * 1024.0
    total_gib = round(total_kib / kib_to_gib, 2)
    used_gib = round(used_kib / kib_to_gib, 2)
    avail_gib = round(avail_kib / kib_to_gib, 2)
    ceiling_gib = float(settings.memory_ceiling_gib)

    return {
        "total_gib": total_gib,
        "used_gib": used_gib,
        "available_gib": avail_gib,
        "ceiling_gib": ceiling_gib,
        "min_headroom_gib": float(settings.memory_min_headroom_gib),
        "used_pct": round((used_gib / total_gib) * 100.0, 1) if total_gib > 0 else 0.0,
        "within_ceiling": used_gib <= ceiling_gib,
    }


def _read_nvidia_smi() -> dict[str, Any]:
    """Query nvidia-smi for GPU utilization, temperature, and power draw."""
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=2.5,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return {
                "available": False,
                "name": "unknown",
                "util_pct": None,
                "temp_c": None,
                "power_w": None,
            }
        first_line = proc.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        if len(parts) < 4:
            return {"available": False, "raw": first_line}

        def _parse_float(val: str) -> float | None:
            try:
                return float(val)
            except ValueError:
                return None

        return {
            "available": True,
            "name": parts[0],
            "util_pct": _parse_float(parts[1]),
            "temp_c": _parse_float(parts[2]),
            "power_w": _parse_float(parts[3]),
        }
    except (OSError, subprocess.TimeoutExpired):
        return {
            "available": False,
            "name": "unavailable",
            "util_pct": None,
            "temp_c": None,
            "power_w": None,
        }


def _read_nvpmodel() -> dict[str, Any]:
    """Read Jetson Thor power mode via nvpmodel -q."""
    try:
        proc = subprocess.run(
            ["nvpmodel", "-q"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if proc.returncode != 0:
            return {"available": False, "mode": "unknown"}
        lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
        mode = next((ln for ln in lines if "Power Mode" in ln), lines[0] if lines else "unknown")
        return {"available": True, "mode": mode}
    except (OSError, subprocess.TimeoutExpired):
        return {"available": False, "mode": "unavailable"}


def _router_base_url(settings: Settings) -> str:
    base = settings.router_url.rstrip("/")
    if base.endswith("/v1"):
        base = base[:-3]
    return base.rstrip("/")


async def _fetch_router_status(settings: Settings) -> dict[str, Any]:
    """Fetch live model router status from GET /router/status."""
    url = f"{_router_base_url(settings)}/router/status"
    try:
        async with httpx.AsyncClient(timeout=2.0) as client:
            resp = await client.get(url)
            if resp.status_code == 200:
                data = resp.json()
                return {"online": True, "url": url, "status": data}
            return {"online": False, "url": url, "http_status": resp.status_code}
    except Exception as exc:
        return {"online": False, "url": url, "error": str(exc)}


async def _fetch_openhands_status(settings: Settings) -> dict[str, Any]:
    """Check local OpenHands server reachability with a quick 1s timeout."""
    base = settings.openhands_url.rstrip("/")
    last_error: str | None = None
    last_status: int | None = None
    try:
        async with httpx.AsyncClient(timeout=1.0) as client:
            for path in ("/api/options/config", "/"):
                url = f"{base}{path}"
                try:
                    resp = await client.get(url)
                    last_status = resp.status_code
                    if resp.status_code < 500:
                        return {
                            "online": True,
                            "url": base,
                            "http_status": resp.status_code,
                        }
                except Exception as exc:
                    last_error = str(exc)
    except Exception as exc:
        last_error = str(exc)

    payload: dict[str, Any] = {"online": False, "url": base}
    if last_status is not None:
        payload["http_status"] = last_status
    if last_error is not None:
        payload["error"] = last_error
    return payload


async def collect_thor_telemetry(settings: Settings) -> dict[str, Any]:
    """Collect unified RAM, GPU, nvpmodel, Model Router, and OpenHands telemetry for Thor."""
    memory = _read_proc_meminfo(settings)
    gpu, power_mode, router, openhands = await asyncio.gather(
        asyncio.to_thread(_read_nvidia_smi),
        asyncio.to_thread(_read_nvpmodel),
        _fetch_router_status(settings),
        _fetch_openhands_status(settings),
    )
    return {
        "memory": memory,
        "gpu": gpu,
        "nvpmodel": power_mode,
        "router": router,
        "openhands": openhands,
    }


def _attach_plot_urls(exp: dict[str, Any]) -> dict[str, Any]:
    """Enrich an experiment record with secure `/api/artifacts/{run_id}/{filename}` URLs."""
    enriched = dict(exp)
    run_id = str(enriched.get("id") or enriched.get("run_id") or "")
    raw_plots = enriched.get("plot_paths_json") or enriched.get("plot_paths") or []
    urls: list[str] = []
    if run_id and isinstance(raw_plots, list):
        for p in raw_plots:
            name = Path(str(p)).name
            if _SAFE_SEGMENT_RE.match(name):
                urls.append(f"/api/artifacts/{run_id}/{name}")
    enriched["plot_urls"] = urls
    return enriched


def _resolve_artifact_file(
    settings: Settings, repo: LabRepository, run_id: str, filename: str
) -> Path | None:
    """Securely resolve an artifact file path without allowing directory traversal."""
    if not _SAFE_SEGMENT_RE.match(run_id) or not _SAFE_SEGMENT_RE.match(filename):
        raise HTTPException(status_code=400, detail="Invalid artifact identifier or filename.")

    suffix = Path(filename).suffix.lower()
    if suffix not in _ALLOWED_ARTIFACT_EXTS:
        raise HTTPException(
            status_code=403, detail=f"Artifact extension {suffix!r} is not permitted."
        )

    data_root = Path(settings.thor_data_dir).resolve()
    candidate_dirs: list[Path] = []

    # 1. Look up exact artifact_dir recorded on ExperimentRun
    for exp in repo.list_experiments(limit=500):
        if str(exp.get("id")) == run_id and exp.get("artifact_dir"):
            art_dir = Path(str(exp["artifact_dir"])).resolve()
            candidate_dirs.append(art_dir)
            candidate_dirs.append(art_dir / "artifacts")
            break

    # 2. Check standard layout under thor_data_dir/artifacts/<run_id> and experiments/*/<run_id>
    candidate_dirs.append((data_root / "artifacts" / run_id).resolve())
    experiments_root = data_root / "experiments"
    if experiments_root.exists():
        for mission_dir in experiments_root.iterdir():
            if mission_dir.is_dir():
                run_dir = (mission_dir / run_id).resolve()
                if run_dir.exists():
                    candidate_dirs.append(run_dir)
                    candidate_dirs.append(run_dir / "artifacts")

    for base_dir in candidate_dirs:
        if not base_dir.exists() or not base_dir.is_dir():
            continue
        target = (base_dir / filename).resolve()
        if not target.is_relative_to(base_dir):
            raise HTTPException(status_code=400, detail="Path traversal detected.")
        if target.exists() and target.is_file():
            return target

    return None


def create_web_app(
    settings: Settings | None = None,
    repo: LabRepository | None = None,
    daemon: AutonomousLoopDaemon | None = None,
    run_missions_in_process: bool = False,
) -> FastAPI:
    """Create the FastAPI Research Console application.

    When ``run_missions_in_process`` is ``False`` (the default for ``thor-lab web`` when an
    external ``thor-lab daemon`` executes queued missions), mission run/approve endpoints only
    transition missions to ``queued`` in PostgreSQL so only a single executor runs each mission.
    """
    cfg = settings or get_settings()
    cfg.ensure_dirs()
    repository = repo or LabRepository(settings=cfg)
    event_bus = daemon.event_bus if daemon is not None else MissionEventBus()
    loop_daemon = daemon or AutonomousLoopDaemon(settings=cfg, repo=repository, event_bus=event_bus)

    app = FastAPI(
        title="Thor Research Lab Console API",
        version="0.1.0",
        description=(
            "Autonomous scientific research orchestrator & epistemic console for Jetson AGX Thor"
        ),
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.state.settings = cfg
    app.state.repo = repository
    app.state.daemon = loop_daemon
    app.state.event_bus = event_bus
    app.state.run_missions_in_process = run_missions_in_process

    # ------------------------------------------------------------------
    # Health & Hardware Telemetry
    # ------------------------------------------------------------------
    @app.get("/api/health")
    async def api_health() -> dict[str, Any]:
        return {
            "status": "ok",
            "db": repository.status(),
            "data_dir": str(cfg.thor_data_dir),
            "web_port": cfg.web_port,
        }

    @app.get("/api/telemetry")
    async def api_telemetry() -> dict[str, Any]:
        return await collect_thor_telemetry(cfg)

    # ------------------------------------------------------------------
    # Missions
    # ------------------------------------------------------------------
    @app.get("/api/missions")
    async def api_list_missions(
        status: str | None = Query(default=None),
        limit: int = Query(default=50, ge=1, le=200),
    ) -> dict[str, Any]:
        missions = repository.list_missions(status=status, limit=limit)
        return {"missions": missions}

    @app.post("/api/missions", status_code=201)
    async def api_create_mission(payload: MissionCreateRequest) -> dict[str, Any]:
        spec = MissionSpec(
            title=payload.title,
            objective=payload.objective,
            domain=payload.domain,
            max_iterations=payload.max_iterations,
            wall_clock_budget_min=payload.wall_clock_budget_min,
            require_approval_for_gpu=payload.require_approval_for_gpu,
            require_approval_each_iter=payload.require_approval_each_iter,
            allow_openhands=payload.allow_openhands,
            auto_literature_search=payload.auto_literature_search,
            use_gpu=payload.use_gpu,
            parameters=payload.parameters,
        )
        mission = loop_daemon.enqueue_mission(spec)
        if payload.run_now:
            if run_missions_in_process:
                loop_daemon.start_mission_background(mission["id"])
            else:
                mission = repository.update_mission_status(mission["id"], "queued") or mission
        return {"mission": mission}

    @app.get("/api/missions/{mission_id}")
    async def api_get_mission(mission_id: str) -> dict[str, Any]:
        mission = repository.get_mission(mission_id)
        if mission is None:
            raise HTTPException(status_code=404, detail=f"Mission {mission_id!r} not found.")
        iterations = repository.list_iterations(mission_id)
        experiments = [
            _attach_plot_urls(e)
            for e in repository.list_experiments(mission_id=mission_id, limit=100)
        ]
        claims = repository.list_claims(mission_id=mission_id, limit=200)
        approvals = repository.list_approvals(mission_id=mission_id)
        return {
            "mission": mission,
            "iterations": iterations,
            "experiments": experiments,
            "claims": claims,
            "approvals": approvals,
            "recent_events": event_bus.recent_events(mission_id),
        }

    @app.post("/api/missions/{mission_id}/run")
    async def api_run_mission(mission_id: str) -> dict[str, Any]:
        mission = repository.get_mission(mission_id)
        if mission is None:
            raise HTTPException(status_code=404, detail=f"Mission {mission_id!r} not found.")
        repository.update_mission_status(mission_id, "queued")
        if run_missions_in_process:
            loop_daemon.start_mission_background(mission_id)
            return {"mission_id": mission_id, "status": "running"}
        return {"mission_id": mission_id, "status": "queued"}

    @app.post("/api/missions/{mission_id}/pause")
    async def api_pause_mission(mission_id: str) -> dict[str, Any]:
        updated = loop_daemon.pause_mission(mission_id)
        if updated is None:
            raise HTTPException(status_code=404, detail=f"Mission {mission_id!r} not found.")
        return {"mission": updated}

    @app.get("/api/missions/{mission_id}/events")
    async def api_mission_events(mission_id: str) -> EventSourceResponse:
        mission = repository.get_mission(mission_id)
        if mission is None:
            raise HTTPException(status_code=404, detail=f"Mission {mission_id!r} not found.")

        async def _event_generator():
            # Emit initial snapshot of DB iterations so reconnecting browsers have full timeline
            for it in repository.list_iterations(mission_id):
                yield {
                    "event": "iteration",
                    "data": json.dumps(
                        {
                            "timestamp": it.get("created_at"),
                            "mission_id": mission_id,
                            "iteration": it.get("iteration"),
                            "node": it.get("node_name"),
                            "event": "history",
                            "summary": it.get("summary"),
                            "payload": it.get("state_json") or {},
                        }
                    ),
                }
            async for event in event_bus.subscribe(mission_id, replay_history=False):
                yield {
                    "event": str(event.get("event") or "update"),
                    "data": json.dumps(event, default=str),
                }

        return EventSourceResponse(_event_generator(), ping=15)

    # ------------------------------------------------------------------
    # Approvals
    # ------------------------------------------------------------------
    @app.get("/api/approvals")
    async def api_list_approvals(
        mission_id: str | None = Query(default=None),
        decision: str | None = Query(default=None),
    ) -> dict[str, Any]:
        approvals = repository.list_approvals(mission_id=mission_id, decision=decision)
        return {"approvals": approvals}

    @app.post("/api/approvals/{approval_id}/decide")
    async def api_decide_approval(
        approval_id: str, payload: ApprovalDecisionRequest
    ) -> dict[str, Any]:
        updated = loop_daemon.decide_approval(
            approval_id,
            decision=payload.decision,
            reviewer_note=payload.reviewer_note,
        )
        if updated is None:
            raise HTTPException(status_code=404, detail=f"Approval {approval_id!r} not found.")
        if payload.decision == "approved":
            if run_missions_in_process and payload.auto_resume:
                loop_daemon.start_mission_background(updated["mission_id"])
            else:
                repository.update_mission_status(updated["mission_id"], "queued")
        return {"approval": updated}

    # ------------------------------------------------------------------
    # Epistemic Claims & Experiments
    # ------------------------------------------------------------------
    @app.get("/api/claims")
    async def api_list_claims(
        mission_id: str | None = Query(default=None),
        status: str | None = Query(default=None),
        limit: int = Query(default=100, ge=1, le=500),
    ) -> dict[str, Any]:
        claims = repository.list_claims(mission_id=mission_id, status=status, limit=limit)
        return {"claims": claims}

    @app.get("/api/experiments")
    async def api_list_experiments(
        mission_id: str | None = Query(default=None),
        only_failed: bool = Query(default=False),
        limit: int = Query(default=50, ge=1, le=300),
    ) -> dict[str, Any]:
        experiments = [
            _attach_plot_urls(e)
            for e in repository.list_experiments(
                mission_id=mission_id, only_failed=only_failed, limit=limit
            )
        ]
        return {"experiments": experiments}

    @app.get("/api/artifacts/{run_id}/{filename}")
    async def api_get_artifact(run_id: str, filename: str) -> FileResponse:
        target = _resolve_artifact_file(cfg, repository, run_id, filename)
        if target is None:
            raise HTTPException(
                status_code=404,
                detail=f"Artifact {filename!r} not found for run {run_id!r}.",
            )
        return FileResponse(path=target)

    # ------------------------------------------------------------------
    # Serve built React/Vite frontend when dist/ exists
    # ------------------------------------------------------------------
    frontend_dist = Path(__file__).resolve().parent / "frontend" / "dist"
    index_html = frontend_dist / "index.html"
    if frontend_dist.exists() and index_html.exists():
        assets_dir = frontend_dist / "assets"
        if assets_dir.exists():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="frontend-assets")

        @app.get("/{full_path:path}", include_in_schema=False)
        async def serve_spa(full_path: str):
            if full_path.startswith("api/"):
                return JSONResponse(status_code=404, content={"detail": "Not Found"})
            candidate = (frontend_dist / full_path).resolve()
            if (
                full_path
                and candidate.is_relative_to(frontend_dist.resolve())
                and candidate.is_file()
            ):
                return FileResponse(candidate)
            return FileResponse(index_html)

    return app
