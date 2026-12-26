"""OpenHands coding delegation adapter with strict workspace isolation."""

from __future__ import annotations

import asyncio
import logging
import re
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict, Field

from thor_lab.config import Settings, get_settings

logger = logging.getLogger(__name__)

_MISSION_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_TERMINAL_STATES = {"completed", "finished", "stopped", "done", "failed", "error"}


class OpenHandsTask(BaseModel):
    """Task specification delegated to an OpenHands coding agent."""

    model_config = ConfigDict(extra="ignore")

    mission_id: str
    task_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    instruction: str
    repo_subdir: str = ""
    max_iterations: int = 25
    timeout_sec: int = 900


class OpenHandsResult(BaseModel):
    """Structured outcome returned after OpenHands task execution."""

    task_id: str
    workspace_path: str
    status: str
    summary: str
    git_diff: str = ""
    test_output: str = ""
    changed_files: list[str] = Field(default_factory=list)


class OpenHandsAdapter:
    """Submits coding tasks to the local OpenHands REST API inside a confined workspace."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        http_client: httpx.AsyncClient | None = None,
        poll_interval_sec: float = 2.0,
    ) -> None:
        self.settings = settings or get_settings()
        self._external_http_client = http_client
        self.poll_interval_sec = float(poll_interval_sec)

    def resolve_workspace(self, mission_id: str, repo_subdir: str = "") -> Path:
        """Resolve and validate workspace strictly under `thor_data_dir/workspaces/<mission_id>`.

        Raises ValueError on any path traversal, absolute path, invalid mission_id,
        or symlink escape outside the mission workspace root.
        """
        if (
            not mission_id
            or "\x00" in mission_id
            or "/" in mission_id
            or "\\" in mission_id
            or ".." in mission_id
            or not _MISSION_ID_RE.match(mission_id)
        ):
            raise ValueError(f"Invalid mission_id for workspace: {mission_id!r}")

        workspaces_root = (Path(self.settings.thor_data_dir) / "workspaces").resolve()
        mission_root = (workspaces_root / mission_id).resolve()

        if not mission_root.is_relative_to(workspaces_root) or mission_root == workspaces_root:
            raise ValueError(f"Mission workspace escapes workspaces root: {mission_id!r}")

        if not repo_subdir:
            return mission_root

        if "\x00" in repo_subdir:
            raise ValueError("Null byte not allowed in repo_subdir")

        sub_path = Path(repo_subdir)
        if sub_path.is_absolute():
            raise ValueError(f"Absolute path not allowed for repo_subdir: {repo_subdir!r}")
        if ".." in sub_path.parts:
            raise ValueError(
                f"Parent directory traversal ('..') not allowed in repo_subdir: {repo_subdir!r}"
            )

        target = (mission_root / sub_path).resolve()
        if not target.is_relative_to(mission_root):
            raise ValueError(f"Resolved workspace {target} escapes mission root {mission_root}")
        return target

    @staticmethod
    def _capture_git_state(workspace: Path) -> tuple[str, list[str]]:
        """Capture `git diff` and changed file list inside `workspace` if it is a git repo."""
        if not workspace.exists():
            return "", []
        try:
            check = subprocess.run(
                ["git", "-C", str(workspace), "rev-parse", "--is-inside-work-tree"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if check.returncode != 0 or check.stdout.strip() != "true":
                return "", []

            status_proc = subprocess.run(
                ["git", "-C", str(workspace), "status", "--porcelain"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            changed_files: list[str] = []
            for line in status_proc.stdout.splitlines():
                if len(line) >= 4:
                    entry = line[3:].strip()
                    if " -> " in entry:
                        entry = entry.split(" -> ", 1)[1].strip()
                    if entry:
                        changed_files.append(entry)

            diff_proc = subprocess.run(
                ["git", "-C", str(workspace), "diff"],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            return diff_proc.stdout, changed_files
        except (OSError, subprocess.TimeoutExpired) as exc:
            logger.warning("Failed to capture git state in %s: %s", workspace, exc)
            return "", []

    async def _submit_and_poll(
        self,
        client: httpx.AsyncClient,
        task: OpenHandsTask,
        workspace: Path,
    ) -> OpenHandsResult:
        base_url = self.settings.openhands_url.rstrip("/")
        payload = {
            "task_id": task.task_id,
            "mission_id": task.mission_id,
            "initial_user_msg": task.instruction,
            "workspace_dir": str(workspace),
            "max_iterations": task.max_iterations,
        }

        try:
            submit_resp = await client.post(
                f"{base_url}/api/conversations",
                json=payload,
                timeout=30.0,
            )
        except httpx.HTTPError as exc:
            return OpenHandsResult(
                task_id=task.task_id,
                workspace_path=str(workspace),
                status="service_offline",
                summary=f"OpenHands service unavailable at {base_url}: {exc}",
            )

        if submit_resp.status_code >= 400:
            return OpenHandsResult(
                task_id=task.task_id,
                workspace_path=str(workspace),
                status="failed",
                summary=(
                    f"OpenHands rejected task submission with HTTP "
                    f"{submit_resp.status_code}: {submit_resp.text[:500]}"
                ),
            )

        try:
            submit_data: dict[str, Any] = submit_resp.json()
        except ValueError:
            submit_data = {}

        conversation_id = (
            submit_data.get("conversation_id") or submit_data.get("id") or task.task_id
        )

        # If the server completed synchronously in the POST response, return immediately.
        initial_status = str(submit_data.get("status", "")).lower()
        if initial_status in _TERMINAL_STATES:
            git_diff, changed_files = self._capture_git_state(workspace)
            return OpenHandsResult(
                task_id=task.task_id,
                workspace_path=str(workspace),
                status=_normalize_status(initial_status),
                summary=str(submit_data.get("summary") or f"Task {initial_status}"),
                git_diff=git_diff,
                test_output=str(submit_data.get("test_output", "")),
                changed_files=changed_files,
            )

        deadline = time.monotonic() + task.timeout_sec
        last_summary = ""
        last_test_output = ""

        while time.monotonic() < deadline:
            try:
                poll_resp = await client.get(
                    f"{base_url}/api/conversations/{conversation_id}",
                    timeout=15.0,
                )
            except httpx.HTTPError as exc:
                git_diff, changed_files = self._capture_git_state(workspace)
                return OpenHandsResult(
                    task_id=task.task_id,
                    workspace_path=str(workspace),
                    status="service_offline",
                    summary=f"Lost connection to OpenHands during polling: {exc}",
                    git_diff=git_diff,
                    test_output=last_test_output,
                    changed_files=changed_files,
                )

            if poll_resp.status_code >= 400:
                git_diff, changed_files = self._capture_git_state(workspace)
                return OpenHandsResult(
                    task_id=task.task_id,
                    workspace_path=str(workspace),
                    status="failed",
                    summary=(
                        f"OpenHands polling returned HTTP {poll_resp.status_code}: "
                        f"{poll_resp.text[:500]}"
                    ),
                    git_diff=git_diff,
                    test_output=last_test_output,
                    changed_files=changed_files,
                )

            poll_data: dict[str, Any] = poll_resp.json()
            raw_status = str(poll_data.get("status", "running")).lower()
            last_summary = str(poll_data.get("summary") or last_summary)
            last_test_output = str(poll_data.get("test_output") or last_test_output)

            if raw_status in _TERMINAL_STATES:
                git_diff, changed_files = self._capture_git_state(workspace)
                return OpenHandsResult(
                    task_id=task.task_id,
                    workspace_path=str(workspace),
                    status=_normalize_status(raw_status),
                    summary=last_summary or f"OpenHands task finished ({raw_status})",
                    git_diff=git_diff,
                    test_output=last_test_output,
                    changed_files=changed_files,
                )

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            await asyncio.sleep(min(self.poll_interval_sec, remaining))

        git_diff, changed_files = self._capture_git_state(workspace)
        return OpenHandsResult(
            task_id=task.task_id,
            workspace_path=str(workspace),
            status="timeout",
            summary=last_summary or f"OpenHands task timed out after {task.timeout_sec}s",
            git_diff=git_diff,
            test_output=last_test_output,
            changed_files=changed_files,
        )

    async def run_task(self, task: OpenHandsTask) -> OpenHandsResult:
        """Validate workspace boundaries, delegate task to OpenHands, and collect git diff."""
        workspace = self.resolve_workspace(task.mission_id, task.repo_subdir)
        workspace.mkdir(parents=True, exist_ok=True)

        if self._external_http_client is not None:
            return await self._submit_and_poll(self._external_http_client, task, workspace)

        async with httpx.AsyncClient(timeout=30.0) as client:
            return await self._submit_and_poll(client, task, workspace)


def _normalize_status(raw_status: str) -> str:
    if raw_status in {"completed", "finished", "done", "stopped"}:
        return "completed"
    if raw_status in {"failed", "error"}:
        return "failed"
    return raw_status
