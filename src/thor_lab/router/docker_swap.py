"""Specialist backend hot-swapping via Docker Compose with memory guard enforcement."""

from __future__ import annotations

import asyncio
import logging
import shutil
import time
from pathlib import Path
from typing import Literal

import httpx
from pydantic import BaseModel, Field

from thor_lab.config import Settings, get_settings
from thor_lab.router.memory_guard import MemoryGuard

logger = logging.getLogger(__name__)


class BackendSpec(BaseModel):
    """Specification for an inference backend managed by the router."""

    name: str
    backend_type: Literal["vllm", "llamacpp", "trt_edgellm"]
    base_url: str
    model_id: str
    estimated_gib: float = Field(..., ge=0.0)
    compose_service: str | None = None
    compose_profile: str | None = None


class SwapResult(BaseModel):
    """Outcome of a specialist load or unload operation."""

    loaded: bool
    active_backend: str | None = None
    fallback_to_primary: bool = False
    reason: str
    elapsed_sec: float = 0.0


class SpecialistManager:
    """Manages on-demand loading, hot-swapping, and idle unloading of specialist backends."""

    def __init__(
        self,
        settings: Settings | None = None,
        memory_guard: MemoryGuard | None = None,
        compose_file: Path | str | None = None,
        http_client: httpx.AsyncClient | None = None,
        health_poll_timeout_sec: float = 120.0,
        health_poll_interval_sec: float = 1.0,
    ) -> None:
        self.settings = settings or get_settings()
        self.memory_guard = memory_guard or MemoryGuard.from_settings(self.settings)
        self.compose_file = self._resolve_compose_file(compose_file)
        self._external_http_client = http_client
        self.health_poll_timeout_sec = float(health_poll_timeout_sec)
        self.health_poll_interval_sec = float(health_poll_interval_sec)

        self.active_specialist: BackendSpec | None = None
        self.last_used_monotonic: float | None = None
        self.fallback_to_primary: bool = False
        self._lock = asyncio.Lock()

    @staticmethod
    def _resolve_compose_file(compose_file: Path | str | None) -> Path:
        if compose_file is not None:
            return Path(compose_file)
        default_rel = Path("infra/docker-compose.inference.yml")
        if default_rel.exists():
            return default_rel
        # Resolve relative to repo root (src/thor_lab/router/docker_swap.py -> repo root)
        repo_root = Path(__file__).resolve().parents[3]
        candidate = repo_root / default_rel
        return candidate if candidate.exists() else default_rel

    def touch(self) -> None:
        """Record activity on the currently active specialist backend."""
        self.last_used_monotonic = time.monotonic()

    def idle_seconds(self) -> float | None:
        """Return seconds since the active specialist was last used, or None if inactive."""
        if self.active_specialist is None or self.last_used_monotonic is None:
            return None
        return max(0.0, time.monotonic() - self.last_used_monotonic)

    def is_idle_expired(self, ttl_sec: int | None = None) -> bool:
        """Return True if an active specialist has exceeded its idle TTL."""
        idle = self.idle_seconds()
        if idle is None:
            return False
        limit = self.settings.specialist_idle_ttl_sec if ttl_sec is None else int(ttl_sec)
        return idle >= limit

    async def check_backend_health(self, base_url: str, timeout_sec: float = 3.0) -> bool:
        """Probe `/health` then `/v1/models` on a backend URL."""
        base = base_url.rstrip("/")
        endpoints = (f"{base}/health", f"{base}/v1/models")

        if self._external_http_client is not None:
            return await self._probe_endpoints(self._external_http_client, endpoints, timeout_sec)

        async with httpx.AsyncClient(timeout=timeout_sec) as client:
            return await self._probe_endpoints(client, endpoints, timeout_sec)

    @staticmethod
    async def _probe_endpoints(
        client: httpx.AsyncClient,
        endpoints: tuple[str, ...],
        timeout_sec: float,
    ) -> bool:
        for url in endpoints:
            try:
                resp = await client.get(url, timeout=timeout_sec)
                if resp.status_code == 200:
                    return True
            except httpx.HTTPError:
                continue
        return False

    async def _docker_available(self) -> bool:
        """Return True when the Docker CLI and daemon are accessible."""
        if shutil.which("docker") is None:
            return False
        try:
            proc = await asyncio.create_subprocess_exec(
                "docker",
                "info",
                "--format",
                "{{.ServerVersion}}",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            await asyncio.wait_for(proc.communicate(), timeout=5.0)
            return proc.returncode == 0
        except (TimeoutError, OSError):
            return False

    async def _run_compose(
        self,
        args: list[str],
        *,
        profile: str | None = None,
        timeout_sec: float = 120.0,
    ) -> tuple[int, str, str]:
        """Run a `docker compose -f infra/docker-compose.inference.yml ...` command."""
        cmd = ["docker", "compose", "-f", str(self.compose_file)]
        if profile:
            cmd.extend(["--profile", profile])
        cmd.extend(args)
        logger.info("Executing compose command: %s", " ".join(cmd))
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout_sec)
            return (
                proc.returncode if proc.returncode is not None else 1,
                stdout_b.decode("utf-8", errors="replace"),
                stderr_b.decode("utf-8", errors="replace"),
            )
        except TimeoutError:
            return 124, "", f"docker compose timed out after {timeout_sec}s"
        except OSError as exc:
            return 127, "", f"Failed to execute docker compose: {exc}"

    async def _wait_until_healthy(self, base_url: str) -> bool:
        """Poll backend health until ready or health_poll_timeout_sec elapses."""
        deadline = time.monotonic() + self.health_poll_timeout_sec
        while True:
            if await self.check_backend_health(base_url, timeout_sec=3.0):
                return True
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            await asyncio.sleep(min(self.health_poll_interval_sec, remaining))

    async def ensure_loaded(self, spec: BackendSpec) -> SwapResult:
        """Ensure the requested specialist backend is loaded and healthy.

        Thread/coroutine safe via an async lock. Enforces MemoryGuard admission,
        stops conflicting specialist containers when swapping, starts the target
        compose service, and polls `/health` or `/v1/models`. Sets
        `fallback_to_primary = True` when memory is constrained or Docker is
        unavailable.
        """
        started = time.monotonic()
        async with self._lock:
            # Fast path: requested specialist is already active and healthy.
            if self.active_specialist is not None and self.active_specialist.name == spec.name:
                if await self.check_backend_health(spec.base_url):
                    self.touch()
                    self.fallback_to_primary = False
                    return SwapResult(
                        loaded=True,
                        active_backend=spec.name,
                        fallback_to_primary=False,
                        reason=f"Specialist '{spec.name}' is already loaded and healthy",
                        elapsed_sec=round(time.monotonic() - started, 3),
                    )
                # Active specialist died unexpectedly; clear state before recovery.
                self.active_specialist = None
                self.last_used_monotonic = None

            # Check MemoryGuard admission (accounting for memory reclaimable by
            # stopping a conflicting specialist).
            reclaimable_gib = (
                self.active_specialist.estimated_gib
                if (self.active_specialist is not None and self.active_specialist.name != spec.name)
                else 0.0
            )
            effective_required = max(0.0, spec.estimated_gib - reclaimable_gib)
            admitted, guard_reason = self.memory_guard.can_admit(effective_required)
            if not admitted:
                self.fallback_to_primary = True
                logger.warning("MemoryGuard denied specialist '%s': %s", spec.name, guard_reason)
                return SwapResult(
                    loaded=False,
                    active_backend=(
                        self.active_specialist.name if self.active_specialist else None
                    ),
                    fallback_to_primary=True,
                    reason=f"MemoryGuard rejected '{spec.name}': {guard_reason}",
                    elapsed_sec=round(time.monotonic() - started, 3),
                )

            # If no conflicting specialist is active and target endpoint is already healthy
            # (e.g. manually launched outside compose), adopt it immediately.
            if self.active_specialist is None and await self.check_backend_health(spec.base_url):
                self.active_specialist = spec
                self.touch()
                self.fallback_to_primary = False
                return SwapResult(
                    loaded=True,
                    active_backend=spec.name,
                    fallback_to_primary=False,
                    reason=f"Adopted already-healthy specialist '{spec.name}' at {spec.base_url}",
                    elapsed_sec=round(time.monotonic() - started, 3),
                )

            # We need Docker Compose to swap/start the container.
            if not spec.compose_service:
                self.fallback_to_primary = True
                return SwapResult(
                    loaded=False,
                    active_backend=(
                        self.active_specialist.name if self.active_specialist else None
                    ),
                    fallback_to_primary=True,
                    reason=(
                        f"Specialist '{spec.name}' is not reachable at {spec.base_url} "
                        "and has no compose_service configured"
                    ),
                    elapsed_sec=round(time.monotonic() - started, 3),
                )

            if not self.compose_file.exists():
                self.fallback_to_primary = True
                return SwapResult(
                    loaded=False,
                    active_backend=(
                        self.active_specialist.name if self.active_specialist else None
                    ),
                    fallback_to_primary=True,
                    reason=f"Compose file not found: {self.compose_file}",
                    elapsed_sec=round(time.monotonic() - started, 3),
                )

            if not await self._docker_available():
                self.fallback_to_primary = True
                return SwapResult(
                    loaded=False,
                    active_backend=(
                        self.active_specialist.name if self.active_specialist else None
                    ),
                    fallback_to_primary=True,
                    reason="Docker daemon is unavailable; falling back to primary",
                    elapsed_sec=round(time.monotonic() - started, 3),
                )

            # Stop conflicting specialist container before starting the new one.
            if self.active_specialist is not None and self.active_specialist.name != spec.name:
                old = self.active_specialist
                if old.compose_service:
                    await self._run_compose(
                        ["stop", old.compose_service], profile=old.compose_profile
                    )
                    await self._run_compose(
                        ["rm", "-f", old.compose_service], profile=old.compose_profile
                    )
                self.active_specialist = None
                self.last_used_monotonic = None

                # Re-verify memory after releasing the conflicting specialist.
                admitted_after, post_reason = self.memory_guard.can_admit(spec.estimated_gib)
                if not admitted_after:
                    self.fallback_to_primary = True
                    return SwapResult(
                        loaded=False,
                        active_backend=None,
                        fallback_to_primary=True,
                        reason=f"MemoryGuard rejected '{spec.name}' after unload: {post_reason}",
                        elapsed_sec=round(time.monotonic() - started, 3),
                    )

            rc, _stdout, stderr = await self._run_compose(
                ["up", "-d", spec.compose_service],
                profile=spec.compose_profile,
            )
            if rc != 0:
                self.fallback_to_primary = True
                return SwapResult(
                    loaded=False,
                    active_backend=None,
                    fallback_to_primary=True,
                    reason=(
                        f"Failed to start compose service '{spec.compose_service}': "
                        f"{stderr.strip()}"
                    ),
                    elapsed_sec=round(time.monotonic() - started, 3),
                )

            if not await self._wait_until_healthy(spec.base_url):
                self.fallback_to_primary = True
                return SwapResult(
                    loaded=False,
                    active_backend=None,
                    fallback_to_primary=True,
                    reason=(
                        f"Specialist '{spec.name}' did not become healthy at "
                        f"{spec.base_url} within {self.health_poll_timeout_sec:.0f}s"
                    ),
                    elapsed_sec=round(time.monotonic() - started, 3),
                )

            self.active_specialist = spec
            self.touch()
            self.fallback_to_primary = False
            return SwapResult(
                loaded=True,
                active_backend=spec.name,
                fallback_to_primary=False,
                reason=(
                    f"Loaded specialist '{spec.name}' via compose service '{spec.compose_service}'"
                ),
                elapsed_sec=round(time.monotonic() - started, 3),
            )

    async def unload_specialist(self, reason: str = "manual") -> SwapResult:
        """Stop and unload the currently active specialist backend to reclaim RAM."""
        started = time.monotonic()
        async with self._lock:
            if self.active_specialist is None:
                return SwapResult(
                    loaded=False,
                    active_backend=None,
                    fallback_to_primary=self.fallback_to_primary,
                    reason=f"No active specialist to unload ({reason})",
                    elapsed_sec=round(time.monotonic() - started, 3),
                )

            old = self.active_specialist
            stop_note = ""
            if (
                old.compose_service
                and self.compose_file.exists()
                and await self._docker_available()
            ):
                rc, _out, err = await self._run_compose(
                    ["stop", old.compose_service], profile=old.compose_profile
                )
                await self._run_compose(
                    ["rm", "-f", old.compose_service], profile=old.compose_profile
                )
                if rc != 0:
                    stop_note = f" (compose stop warning: {err.strip()})"

            self.active_specialist = None
            self.last_used_monotonic = None
            return SwapResult(
                loaded=False,
                active_backend=None,
                fallback_to_primary=self.fallback_to_primary,
                reason=f"Unloaded specialist '{old.name}' ({reason}){stop_note}",
                elapsed_sec=round(time.monotonic() - started, 3),
            )
