"""Isolated scientific and robotics compute sandbox runner for thor-research-lab."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from thor_lab.config import Settings, get_settings

logger = logging.getLogger(__name__)

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


class ExperimentRequest(BaseModel):
    """Input contract for executing a reproducible experiment inside the sandbox."""

    mission_id: str
    iteration: int = 0
    title: str
    code: str
    params: dict[str, Any] = Field(default_factory=dict)
    seed: int = 42
    use_gpu: bool = False
    timeout_sec: int | None = None
    memory_limit: str | None = None
    extra_files: dict[str, str] = Field(default_factory=dict)
    require_docker: bool = False


class ExperimentResult(BaseModel):
    """Structured execution record returned by SandboxRunner."""

    run_id: str
    mission_id: str
    iteration: int
    success: bool
    exit_code: int
    execution_mode: Literal["docker", "local_subprocess"]
    duration_sec: float
    stdout: str
    stderr: str
    metrics: dict[str, Any] = Field(default_factory=dict)
    artifact_dir: str
    plot_paths: list[str] = Field(default_factory=list)
    code_sha256: str
    git_commit: str | None = None


def _build_harness_source(seed: int, use_gpu: bool) -> str:
    """Generate the deterministic _harness.py entrypoint written into each run directory."""
    mujoco_gl = "egl" if use_gpu else "osmesa"
    return f'''"""Auto-generated reproducibility harness for thor-lab SandboxRunner."""

import os
import random
import runpy
import sys
from pathlib import Path

SEED = {int(seed)}

os.environ["PYTHONHASHSEED"] = str(SEED)
os.environ["THOR_SEED"] = str(SEED)
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MUJOCO_GL", "{mujoco_gl}")
os.environ.setdefault("THOR_PARAMS_PATH", "params.json")
os.environ.setdefault("THOR_ARTIFACTS_DIR", "artifacts")

Path("artifacts").mkdir(parents=True, exist_ok=True)

random.seed(SEED)

try:
    import numpy as np  # type: ignore[import-not-found]
    np.random.seed(SEED)
except Exception:
    pass

try:
    import torch  # type: ignore[import-not-found]
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
except Exception:
    pass

sys.path.insert(0, os.getcwd())
runpy.run_path("script.py", run_name="__main__")
'''


def _validate_mission_id(mission_id: str) -> str:
    """Ensure mission_id is a safe single path segment without traversal."""
    if not mission_id or "/" in mission_id or "\\" in mission_id or ".." in mission_id:
        raise ValueError(f"Invalid mission_id: {mission_id!r}")
    if not _SAFE_ID_RE.match(mission_id):
        raise ValueError(f"mission_id must match {_SAFE_ID_RE.pattern!r}, got {mission_id!r}")
    return mission_id


def _resolve_safe_relpath(base_dir: Path, rel_path: str) -> Path:
    """Resolve a relative file path strictly inside `base_dir`."""
    if not rel_path or "\x00" in rel_path:
        raise ValueError(f"Invalid extra_files path: {rel_path!r}")
    candidate = Path(rel_path)
    if candidate.is_absolute():
        raise ValueError(f"Absolute path not allowed in extra_files: {rel_path!r}")
    resolved_base = base_dir.resolve()
    resolved_target = (resolved_base / candidate).resolve()
    if not resolved_target.is_relative_to(resolved_base) or resolved_target == resolved_base:
        raise ValueError(f"Path traversal detected in extra_files: {rel_path!r}")
    return resolved_target


class SandboxRunner:
    """Executes scientific & robotics Python experiments in Docker or isolated subprocess."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    def _docker_image_available(self) -> bool:
        """Return True if Docker daemon is reachable and the configured sandbox image exists."""
        if shutil.which("docker") is None:
            return False
        try:
            proc = subprocess.run(
                ["docker", "image", "inspect", self.settings.sandbox_image],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
                check=False,
            )
            return proc.returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            return False

    def _build_docker_command(
        self,
        run_dir: Path,
        *,
        memory_limit: str,
        seed: int,
        use_gpu: bool,
    ) -> list[str]:
        mujoco_gl = "egl" if use_gpu else "osmesa"
        # Docker container --tmpfs mount spec (not a host temporary file).
        tmpfs_spec = "/tmp:size=2g"  # nosec B108
        cmd = [
            "docker",
            "run",
            "--rm",
            "--network",
            "none",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges:true",
            "--memory",
            memory_limit,
            "--pids-limit",
            "256",
            "--cpus",
            "8",
            "--read-only",
            "--tmpfs",
            tmpfs_spec,
            "-e",
            "HOME=/tmp",
            "-e",
            f"PYTHONHASHSEED={seed}",
            "-e",
            f"THOR_SEED={seed}",
            "-e",
            "MPLBACKEND=Agg",
            "-e",
            f"MUJOCO_GL={mujoco_gl}",
            "-v",
            f"{run_dir.resolve()}:/work:rw",
            "-w",
            "/work",
        ]
        if hasattr(os, "getuid") and hasattr(os, "getgid"):
            uid, gid = os.getuid(), os.getgid()
            if uid != 0:
                cmd.extend(["--user", f"{uid}:{gid}"])
        if use_gpu:
            cmd.append("--runtime=nvidia")
        cmd.extend([self.settings.sandbox_image, "python3", "_harness.py"])
        return cmd

    @staticmethod
    def _build_scrubbed_env(work_dir: Path, *, seed: int, use_gpu: bool) -> dict[str, str]:
        """Construct a minimal scrubbed environment for local_subprocess execution."""
        tmp_dir = work_dir / ".tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        py_bin = str(Path(sys.executable).resolve().parent)
        safe_path = os.pathsep.join([py_bin, "/usr/local/bin", "/usr/bin", "/bin"])
        env: dict[str, str] = {
            "PATH": safe_path,
            "HOME": str(work_dir),
            "TMPDIR": str(tmp_dir),
            "TEMP": str(tmp_dir),
            "TMP": str(tmp_dir),
            "PYTHONHASHSEED": str(seed),
            "THOR_SEED": str(seed),
            "MPLBACKEND": "Agg",
            "MUJOCO_GL": "egl" if use_gpu else "osmesa",
            "PYTHONDONTWRITEBYTECODE": "1",
            "OMP_NUM_THREADS": "4",
            "OPENBLAS_NUM_THREADS": "4",
            "MKL_NUM_THREADS": "4",
            "LC_ALL": "C.UTF-8",
            "LANG": "C.UTF-8",
        }
        if use_gpu:
            for key in ("CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES", "LD_LIBRARY_PATH"):
                if key in os.environ:
                    env[key] = os.environ[key]
        return env

    @staticmethod
    def _stage_run_files(work_dir: Path, req: ExperimentRequest) -> None:
        """Write script.py, params.json, _harness.py, extra_files, and artifacts/."""
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "artifacts").mkdir(parents=True, exist_ok=True)

        (work_dir / "script.py").write_text(req.code, encoding="utf-8")
        (work_dir / "params.json").write_text(
            json.dumps(req.params, indent=2, sort_keys=True), encoding="utf-8"
        )
        (work_dir / "_harness.py").write_text(
            _build_harness_source(seed=req.seed, use_gpu=req.use_gpu),
            encoding="utf-8",
        )

        for rel_path, content in req.extra_files.items():
            target = _resolve_safe_relpath(work_dir, rel_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")

    @staticmethod
    def _collect_metrics(run_dir: Path) -> dict[str, Any]:
        """Load metrics.json from run root or artifacts/ subdirectory."""
        candidates = (run_dir / "metrics.json", run_dir / "artifacts" / "metrics.json")
        for path in candidates:
            if path.is_file():
                try:
                    data = json.loads(path.read_text(encoding="utf-8"))
                    if isinstance(data, dict):
                        if path != run_dir / "metrics.json":
                            (run_dir / "metrics.json").write_text(
                                json.dumps(data, indent=2, sort_keys=True),
                                encoding="utf-8",
                            )
                        return data
                    return {"value": data}
                except (OSError, ValueError) as exc:
                    logger.warning("Failed to parse %s: %s", path, exc)
                    return {"_metrics_parse_error": str(exc)}
        return {}

    @staticmethod
    def _collect_plots(run_dir: Path) -> list[str]:
        """Return sorted absolute paths to *.png and *.svg plots saved under ./artifacts/."""
        artifacts_dir = run_dir / "artifacts"
        if not artifacts_dir.is_dir():
            return []
        plots: list[str] = []
        for path in sorted(artifacts_dir.rglob("*")):
            if path.is_file() and path.suffix.lower() in {".png", ".svg"}:
                plots.append(str(path.resolve()))
        return plots

    @staticmethod
    def _is_git_vault(experiments_dir: Path) -> bool:
        """Verify experiments_dir is a git repository root (never commit to a parent repo)."""
        if not (experiments_dir / ".git").exists():
            return False
        try:
            proc = subprocess.run(
                ["git", "-C", str(experiments_dir), "rev-parse", "--show-toplevel"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if proc.returncode != 0:
                return False
            return Path(proc.stdout.strip()).resolve() == experiments_dir.resolve()
        except (OSError, subprocess.TimeoutExpired):
            return False

    def _commit_to_vault(
        self,
        experiments_dir: Path,
        run_dir: Path,
        req: ExperimentRequest,
        run_id: str,
    ) -> str | None:
        """Commit run artifacts into the Git vault at experiments_dir if it is a git repo."""
        if not self._is_git_vault(experiments_dir):
            return None

        rel_run = run_dir.resolve().relative_to(experiments_dir.resolve())
        paths_to_stage: list[str] = []
        for name in ("script.py", "params.json", "metrics.json", "result.json", "artifacts"):
            candidate = run_dir / name
            if candidate.exists():
                paths_to_stage.append(str(rel_run / name))
        for extra in req.extra_files:
            candidate = run_dir / extra
            if candidate.exists():
                paths_to_stage.append(str(rel_run / extra))

        if not paths_to_stage:
            return None

        git_env = {
            **os.environ,
            "GIT_AUTHOR_NAME": os.environ.get("GIT_AUTHOR_NAME", "Thor Lab Sandbox"),
            "GIT_AUTHOR_EMAIL": os.environ.get("GIT_AUTHOR_EMAIL", "sandbox@thor-lab.local"),
            "GIT_COMMITTER_NAME": os.environ.get("GIT_COMMITTER_NAME", "Thor Lab Sandbox"),
            "GIT_COMMITTER_EMAIL": os.environ.get("GIT_COMMITTER_EMAIL", "sandbox@thor-lab.local"),
        }

        try:
            add_proc = subprocess.run(
                ["git", "-C", str(experiments_dir), "add", "--", *paths_to_stage],
                capture_output=True,
                text=True,
                timeout=15,
                env=git_env,
                check=False,
            )
            if add_proc.returncode != 0:
                logger.warning("git add failed in experiments vault: %s", add_proc.stderr)
                return None

            commit_msg = f"exp({req.mission_id}): iter {req.iteration} {req.title} [{run_id}]"
            commit_proc = subprocess.run(
                ["git", "-C", str(experiments_dir), "commit", "-m", commit_msg],
                capture_output=True,
                text=True,
                timeout=15,
                env=git_env,
                check=False,
            )
            if commit_proc.returncode != 0:
                logger.warning(
                    "git commit failed in experiments vault: %s %s",
                    commit_proc.stdout,
                    commit_proc.stderr,
                )
                return None

            rev_proc = subprocess.run(
                ["git", "-C", str(experiments_dir), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                timeout=5,
                env=git_env,
                check=False,
            )
            return rev_proc.stdout.strip() if rev_proc.returncode == 0 else None
        except (OSError, subprocess.TimeoutExpired) as exc:
            logger.warning("Git vault commit failed: %s", exc)
            return None

    def _copy_back_from_temp(self, tmp_dir: Path, artifact_dir: Path) -> None:
        """Copy execution outputs from isolated temp dir into persistent artifact_dir."""
        artifact_dir.mkdir(parents=True, exist_ok=True)
        for item in tmp_dir.iterdir():
            if item.name == ".tmp":
                continue
            dest = artifact_dir / item.name
            if item.is_dir():
                shutil.copytree(item, dest, dirs_exist_ok=True)
            else:
                shutil.copy2(item, dest)

    def run(self, request: ExperimentRequest) -> ExperimentResult:
        """Execute an ExperimentRequest in Docker (preferred) or isolated local subprocess."""
        safe_mission = _validate_mission_id(request.mission_id)
        timeout_sec = (
            request.timeout_sec
            if request.timeout_sec is not None
            else self.settings.sandbox_timeout_sec
        )
        memory_limit = request.memory_limit or self.settings.sandbox_memory_limit
        code_sha256 = hashlib.sha256(request.code.encode("utf-8")).hexdigest()

        ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        run_id = f"iter{request.iteration:03d}_{ts}_{uuid.uuid4().hex[:8]}"

        experiments_dir = Path(self.settings.thor_data_dir) / "experiments"
        artifact_dir = experiments_dir / safe_mission / run_id
        artifact_dir.mkdir(parents=True, exist_ok=True)

        use_docker = self._docker_image_available()
        if not use_docker and request.require_docker:
            raise RuntimeError(
                f"Docker daemon or sandbox image '{self.settings.sandbox_image}' is "
                "unavailable while require_docker=True"
            )

        execution_mode: Literal["docker", "local_subprocess"] = (
            "docker" if use_docker else "local_subprocess"
        )
        started = time.monotonic()
        stdout = ""
        stderr = ""
        exit_code = -1

        if use_docker:
            self._stage_run_files(artifact_dir, request)
            cmd = self._build_docker_command(
                artifact_dir,
                memory_limit=memory_limit,
                seed=request.seed,
                use_gpu=request.use_gpu,
            )
            try:
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=timeout_sec,
                    check=False,
                )
                stdout = proc.stdout
                stderr = proc.stderr
                exit_code = proc.returncode
            except subprocess.TimeoutExpired as exc:
                stdout = _decode_timeout_stream(exc.stdout)
                stderr = (
                    _decode_timeout_stream(exc.stderr)
                    + f"\n[SandboxRunner] Execution timed out after {timeout_sec}s"
                ).strip()
                exit_code = 124
        else:
            with tempfile.TemporaryDirectory(prefix="thor_sandbox_") as tmp_raw:
                tmp_dir = Path(tmp_raw)
                self._stage_run_files(tmp_dir, request)
                scrubbed_env = self._build_scrubbed_env(
                    tmp_dir, seed=request.seed, use_gpu=request.use_gpu
                )
                try:
                    proc = subprocess.run(
                        [sys.executable, "_harness.py"],
                        cwd=str(tmp_dir),
                        env=scrubbed_env,
                        capture_output=True,
                        text=True,
                        timeout=timeout_sec,
                        check=False,
                    )
                    stdout = proc.stdout
                    stderr = proc.stderr
                    exit_code = proc.returncode
                except subprocess.TimeoutExpired as exc:
                    stdout = _decode_timeout_stream(exc.stdout)
                    stderr = (
                        _decode_timeout_stream(exc.stderr)
                        + f"\n[SandboxRunner] Execution timed out after {timeout_sec}s"
                    ).strip()
                    exit_code = 124
                self._copy_back_from_temp(tmp_dir, artifact_dir)

        duration_sec = round(time.monotonic() - started, 4)
        metrics = self._collect_metrics(artifact_dir)
        plot_paths = self._collect_plots(artifact_dir)
        success = exit_code == 0

        result = ExperimentResult(
            run_id=run_id,
            mission_id=safe_mission,
            iteration=request.iteration,
            success=success,
            exit_code=exit_code,
            execution_mode=execution_mode,
            duration_sec=duration_sec,
            stdout=stdout,
            stderr=stderr,
            metrics=metrics,
            artifact_dir=str(artifact_dir.resolve()),
            plot_paths=plot_paths,
            code_sha256=code_sha256,
            git_commit=None,
        )

        # Persist result.json before committing into the Git vault.
        (artifact_dir / "result.json").write_text(
            result.model_dump_json(indent=2), encoding="utf-8"
        )

        git_commit = self._commit_to_vault(experiments_dir, artifact_dir, request, run_id)
        if git_commit is not None:
            result = result.model_copy(update={"git_commit": git_commit})
            (artifact_dir / "result.json").write_text(
                result.model_dump_json(indent=2), encoding="utf-8"
            )

        return result

    async def arun(self, request: ExperimentRequest) -> ExperimentResult:
        """Async wrapper around `run()` suitable for LangGraph / FastAPI callers."""
        return await asyncio.to_thread(self.run, request)


def _decode_timeout_stream(stream: str | bytes | None) -> str:
    if stream is None:
        return ""
    if isinstance(stream, bytes):
        return stream.decode("utf-8", errors="replace")
    return stream
