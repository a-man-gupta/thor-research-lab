"""Unit tests for the Memory-Aware Model Router, SandboxRunner, and OpenHandsAdapter."""

from __future__ import annotations

import asyncio
import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from thor_lab.config import Settings
from thor_lab.router import (
    ROLE_ROUTES,
    BackendSpec,
    MemoryGuard,
    SpecialistManager,
    create_router_app,
    read_meminfo,
)
from thor_lab.sandbox import (
    CONTROL_LQR_MPC_TEMPLATE,
    EXPERIMENT_TEMPLATES,
    PYTORCH_OPTIMIZER_TEMPLATE,
    SYMPY_VERIFICATION_TEMPLATE,
    ExperimentRequest,
    OpenHandsAdapter,
    OpenHandsTask,
    SandboxRunner,
    get_template,
)

KIB_PER_GIB = 1024 * 1024


def _write_meminfo(path: Path, total_gib: float, available_gib: float) -> Path:
    total_kb = int(round(total_gib * KIB_PER_GIB))
    avail_kb = int(round(available_gib * KIB_PER_GIB))
    content = (
        f"MemTotal:       {total_kb} kB\n"
        f"MemFree:        {avail_kb // 2} kB\n"
        f"MemAvailable:   {avail_kb} kB\n"
        f"Buffers:        102400 kB\n"
        f"Cached:         204800 kB\n"
    )
    path.write_text(content, encoding="utf-8")
    return path


def _make_settings(tmp_path: Path, **overrides: Any) -> Settings:
    data = {
        "thor_data_dir": tmp_path / "thor_data",
        "primary_model": "nvidia/Qwen3.6-35B-A3B-NVFP4",
        "specialist_model": "nvidia/OpenReasoning-Nemotron-32B",
        "embed_model": "BAAI/bge-m3",
        "rerank_model": "BAAI/bge-reranker-v2-m3",
        "vllm_primary_url": "http://127.0.0.1:8000",
        "specialist_url": "http://127.0.0.1:8001",
        "embed_url": "http://127.0.0.1:8002",
        "memory_ceiling_gib": 98.0,
        "memory_min_headroom_gib": 24.0,
        "specialist_idle_ttl_sec": 900,
        "openhands_url": "http://127.0.0.1:3000",
        "sandbox_image": "thor-lab-sandbox:cu130",
        "sandbox_timeout_sec": 30,
        "sandbox_memory_limit": "16g",
    }
    data.update(overrides)
    return Settings(**data)


# ---------------------------------------------------------------------------
# 1. MemoryGuard & /proc/meminfo tests
# ---------------------------------------------------------------------------


def test_read_meminfo_ok_elevated_critical(tmp_path: Path) -> None:
    ok_file = _write_meminfo(tmp_path / "mem_ok", total_gib=128.0, available_gib=96.0)
    snap_ok = read_meminfo(ok_file)
    assert snap_ok.total_gib == pytest.approx(128.0, abs=1e-3)
    assert snap_ok.available_gib == pytest.approx(96.0, abs=1e-3)
    assert snap_ok.used_gib == pytest.approx(32.0, abs=1e-3)
    assert snap_ok.can_load_specialist is True
    assert snap_ok.pressure_level == "ok"

    # Elevated: used=84 GiB, available=44 GiB -> 84+22=106 > 98 -> cannot load specialist
    elev_file = _write_meminfo(tmp_path / "mem_elev", total_gib=128.0, available_gib=44.0)
    snap_elev = read_meminfo(elev_file)
    assert snap_elev.can_load_specialist is False
    assert snap_elev.pressure_level == "elevated"

    # Critical by ceiling: used=100 GiB >= 98 GiB
    crit_ceiling = _write_meminfo(tmp_path / "mem_crit1", total_gib=128.0, available_gib=28.0)
    assert read_meminfo(crit_ceiling).pressure_level == "critical"

    # Critical by headroom: available=20 GiB <= 24 GiB
    crit_headroom = _write_meminfo(tmp_path / "mem_crit2", total_gib=110.0, available_gib=20.0)
    assert read_meminfo(crit_headroom).pressure_level == "critical"


def test_read_meminfo_missing_fields_raises(tmp_path: Path) -> None:
    bad = tmp_path / "bad_meminfo"
    bad.write_text("Buffers: 1000 kB\n", encoding="utf-8")
    with pytest.raises(ValueError, match="MemTotal"):
        read_meminfo(bad)


def test_memory_guard_thresholds_98_ceiling_and_24_headroom(tmp_path: Path) -> None:
    # Admitted at exact ceiling boundary: used=76 + 22 = 98 <= 98, avail=52 - 22 = 30 >= 24
    mem_exact_ceiling = _write_meminfo(tmp_path / "m1", total_gib=128.0, available_gib=52.0)
    guard = MemoryGuard(ceiling_gib=98.0, min_headroom_gib=24.0, meminfo_path=mem_exact_ceiling)
    admitted, reason = guard.can_admit(22.0)
    assert admitted is True
    assert "Admitted" in reason

    # Rejected by ceiling: used=77 + 22 = 99 > 98 (even though avail=51-22=29 >= 24)
    mem_over_ceiling = _write_meminfo(tmp_path / "m2", total_gib=128.0, available_gib=51.0)
    guard_over = MemoryGuard(ceiling_gib=98.0, min_headroom_gib=24.0, meminfo_path=mem_over_ceiling)
    admitted, reason = guard_over.can_admit(22.0)
    assert admitted is False
    assert "ceiling" in reason

    # Admitted at exact headroom boundary: used=70 + 22 = 92 <= 98, avail=46 - 22 = 24 >= 24
    mem_exact_headroom = _write_meminfo(tmp_path / "m3", total_gib=116.0, available_gib=46.0)
    guard_hr = MemoryGuard(ceiling_gib=98.0, min_headroom_gib=24.0, meminfo_path=mem_exact_headroom)
    admitted, _ = guard_hr.can_admit(22.0)
    assert admitted is True

    # Rejected by headroom: used=70 + 22 = 92 <= 98, avail=45 - 22 = 23 < 24
    mem_low_headroom = _write_meminfo(tmp_path / "m4", total_gib=115.0, available_gib=45.0)
    guard_low_hr = MemoryGuard(
        ceiling_gib=98.0, min_headroom_gib=24.0, meminfo_path=mem_low_headroom
    )
    admitted, reason = guard_low_hr.can_admit(22.0)
    assert admitted is False
    assert "headroom" in reason

    # Negative allocation rejected
    admitted_neg, _ = guard.can_admit(-1.0)
    assert admitted_neg is False


# ---------------------------------------------------------------------------
# 2. Router FastAPI & SpecialistManager tests
# ---------------------------------------------------------------------------


def test_router_role_rewriting_and_specialist_routing(tmp_path: Path) -> None:
    mem_ok = _write_meminfo(tmp_path / "mem_ok", total_gib=128.0, available_gib=96.0)
    settings = _make_settings(tmp_path)
    guard = MemoryGuard.from_settings(settings, meminfo_path=mem_ok)

    captured_requests: list[tuple[str, dict[str, Any]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("/health"):
            return httpx.Response(200, json={"status": "ok"})
        if url.endswith("/v1/models"):
            if ":8000" in url:
                return httpx.Response(
                    200, json={"object": "list", "data": [{"id": settings.primary_model}]}
                )
            return httpx.Response(
                200, json={"object": "list", "data": [{"id": settings.specialist_model}]}
            )
        if url.endswith("/v1/chat/completions"):
            body = json.loads(request.content.decode("utf-8"))
            captured_requests.append((url, body))
            if body.get("stream"):
                sse = (
                    b'data: {"id":"cmpl-1","choices":[{"delta":{"content":"hello"}}]}\n\n'
                    b"data: [DONE]\n\n"
                )
                return httpx.Response(
                    200,
                    content=sse,
                    headers={"content-type": "text/event-stream"},
                )
            return httpx.Response(
                200,
                json={
                    "id": "cmpl-1",
                    "model": body["model"],
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}}],
                },
            )
        if url.endswith("/v1/embeddings"):
            body = json.loads(request.content.decode("utf-8"))
            captured_requests.append((url, body))
            return httpx.Response(
                200, json={"model": body["model"], "data": [{"embedding": [0.1, 0.2]}]}
            )
        if url.endswith("/v1/rerank"):
            body = json.loads(request.content.decode("utf-8"))
            captured_requests.append((url, body))
            return httpx.Response(
                200, json={"model": body["model"], "results": [{"index": 0, "score": 0.99}]}
            )
        return httpx.Response(404)

    async_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    app = create_router_app(
        settings,
        memory_guard=guard,
        http_client=async_client,
        reaper_interval_sec=3600.0,
    )

    with TestClient(app) as client:
        # Health & status
        r_health = client.get("/health")
        assert r_health.status_code == 200
        assert r_health.json()["pressure_level"] == "ok"

        r_status = client.get("/router/status")
        assert r_status.status_code == 200
        status_data = r_status.json()
        assert status_data["memory"]["total_gib"] == pytest.approx(128.0, abs=1e-3)
        assert set(status_data["role_routes"].keys()) == set(ROLE_ROUTES.keys())

        # /v1/models lists all logical lab/* aliases
        r_models = client.get("/v1/models")
        assert r_models.status_code == 200
        model_ids = {m["id"] for m in r_models.json()["data"]}
        assert set(ROLE_ROUTES.keys()).issubset(model_ids)

        # Primary alias rewrite: lab/principal -> primary_model on :8000
        r_prim = client.post(
            "/v1/chat/completions",
            json={"model": "lab/principal", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r_prim.status_code == 200
        assert r_prim.headers["x-thor-backend"] == "primary"
        assert r_prim.headers["x-thor-fallback"] == "none"
        assert r_prim.json()["model"] == settings.primary_model
        assert captured_requests[-1][0] == "http://127.0.0.1:8000/v1/chat/completions"

        # Specialist alias rewrite: lab/math-science -> specialist_model on :8001
        r_spec = client.post(
            "/v1/chat/completions",
            json={"model": "lab/math-science", "messages": [{"role": "user", "content": "prove"}]},
        )
        assert r_spec.status_code == 200
        assert r_spec.headers["x-thor-backend"] == "specialist"
        assert r_spec.headers["x-thor-fallback"] == "none"
        assert r_spec.json()["model"] == settings.specialist_model
        assert captured_requests[-1][0] == "http://127.0.0.1:8001/v1/chat/completions"

        # Streaming SSE proxying
        with client.stream(
            "POST",
            "/v1/chat/completions",
            json={
                "model": "lab/vision",
                "stream": True,
                "messages": [{"role": "user", "content": "describe"}],
            },
        ) as r_stream:
            assert r_stream.status_code == 200
            stream_body = b"".join(r_stream.iter_bytes()).decode("utf-8")
            assert "hello" in stream_body
            assert "[DONE]" in stream_body

        # Embeddings & Rerank proxying
        r_emb = client.post("/v1/embeddings", json={"input": ["quantum control"]})
        assert r_emb.status_code == 200
        assert r_emb.json()["model"] == settings.embed_model

        r_rerank = client.post("/v1/rerank", json={"query": "LQR", "documents": ["doc1", "doc2"]})
        assert r_rerank.status_code == 200
        assert r_rerank.json()["model"] == settings.rerank_model

        # Release specialist
        r_rel = client.post("/router/release-specialist")
        assert r_rel.status_code == 200
        assert r_rel.json()["released"] is True
        assert app.state.specialist_manager.active_specialist is None


def test_router_fallback_to_primary_on_memory_pressure(tmp_path: Path) -> None:
    # 90 GiB used, 38 GiB available -> 90 + 22 = 112 > 98 -> specialist admission rejected
    mem_tight = _write_meminfo(tmp_path / "mem_tight", total_gib=128.0, available_gib=38.0)
    settings = _make_settings(tmp_path)
    guard = MemoryGuard.from_settings(settings, meminfo_path=mem_tight)

    routed_urls: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("/v1/chat/completions"):
            body = json.loads(request.content.decode("utf-8"))
            routed_urls.append((url, body["model"]))
            return httpx.Response(
                200,
                json={
                    "id": "cmpl-fb",
                    "model": body["model"],
                    "choices": [
                        {"index": 0, "message": {"role": "assistant", "content": "fallback ok"}}
                    ],
                },
            )
        return httpx.Response(200, json={"status": "ok"})

    async_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    app = create_router_app(
        settings,
        memory_guard=guard,
        http_client=async_client,
        reaper_interval_sec=3600.0,
    )

    with TestClient(app) as client:
        resp = client.post(
            "/v1/chat/completions",
            json={"model": "lab/math-science", "messages": [{"role": "user", "content": "solve"}]},
        )
        assert resp.status_code == 200
        assert resp.headers["x-thor-backend"] == "primary"
        assert resp.headers["x-thor-fallback"] == "primary"
        assert resp.headers["x-thor-upstream-model"] == settings.primary_model
        assert routed_urls == [
            ("http://127.0.0.1:8000/v1/chat/completions", settings.primary_model)
        ]
        assert app.state.specialist_manager.fallback_to_primary is True


def test_specialist_manager_idle_ttl_expiry(tmp_path: Path) -> None:
    mem_ok = _write_meminfo(tmp_path / "mem_ok", total_gib=128.0, available_gib=96.0)
    settings = _make_settings(tmp_path, specialist_idle_ttl_sec=10)
    guard = MemoryGuard.from_settings(settings, meminfo_path=mem_ok)
    manager = SpecialistManager(settings=settings, memory_guard=guard)

    spec = BackendSpec(
        name="specialist",
        backend_type="vllm",
        base_url="http://127.0.0.1:8001",
        model_id=settings.specialist_model,
        estimated_gib=22.0,
    )
    manager.active_specialist = spec
    manager.last_used_monotonic = time.monotonic() - 15.0
    assert manager.is_idle_expired() is True

    res = asyncio.run(manager.unload_specialist(reason="idle_test"))
    assert res.active_backend is None
    assert manager.active_specialist is None


def test_router_primary_unreachable_returns_actionable_502(tmp_path: Path) -> None:
    mem_ok = _write_meminfo(tmp_path / "mem_ok", total_gib=128.0, available_gib=96.0)
    settings = _make_settings(tmp_path)
    guard = MemoryGuard.from_settings(settings, meminfo_path=mem_ok)

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("All connection attempts failed", request=request)

    async_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    app = create_router_app(
        settings,
        memory_guard=guard,
        http_client=async_client,
        reaper_interval_sec=3600.0,
    )

    with TestClient(app) as client:
        resp = client.post(
            "/v1/chat/completions",
            json={"model": "lab/principal", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert resp.status_code == 502
        detail = resp.json()["detail"]
        assert "Primary inference server at http://127.0.0.1:8000 is not ready yet" in detail
        assert "thor-vllm-primary" in detail


# ---------------------------------------------------------------------------
# 3. SandboxRunner & Templates tests
# ---------------------------------------------------------------------------


def test_sandbox_runner_local_execution_seed_metrics_plots_sha_git(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _make_settings(tmp_path)
    experiments_dir = settings.thor_data_dir / "experiments"
    experiments_dir.mkdir(parents=True, exist_ok=True)

    # Initialize a real Git vault at thor_data_dir/experiments
    subprocess.run(["git", "init"], cwd=str(experiments_dir), check=True, capture_output=True)

    runner = SandboxRunner(settings)
    # Force local_subprocess mode deterministically in unit tests
    monkeypatch.setattr(runner, "_docker_image_available", lambda: False)

    script = """
import json
import os
import random
from pathlib import Path
from helper_mod import scale

params = json.loads(Path("params.json").read_text())
val = scale(random.random(), params["factor"])
Path("artifacts/plot.svg").write_text("<svg xmlns='http://www.w3.org/2000/svg'></svg>")
Path("metrics.json").write_text(json.dumps({
    "hash_seed": os.environ.get("PYTHONHASHSEED"),
    "thor_seed": os.environ.get("THOR_SEED"),
    "mpl_backend": os.environ.get("MPLBACKEND"),
    "val": val,
}))
print(f"VAL={val}")
"""
    req = ExperimentRequest(
        mission_id="mission-alpha",
        iteration=1,
        title="deterministic-check",
        code=script,
        params={"factor": 3.0},
        seed=1234,
        extra_files={"helper_mod.py": "def scale(x, f):\n    return round(x * f, 8)\n"},
    )

    res1 = runner.run(req)
    res2 = runner.run(req)

    assert res1.success is True
    assert res1.exit_code == 0
    assert res1.execution_mode == "local_subprocess"
    assert res1.code_sha256 == hashlib.sha256(script.encode("utf-8")).hexdigest()
    assert res1.metrics["hash_seed"] == "1234"
    assert res1.metrics["thor_seed"] == "1234"
    assert res1.metrics["mpl_backend"] == "Agg"
    assert res1.metrics["val"] == res2.metrics["val"]
    assert len(res1.plot_paths) == 1
    assert res1.plot_paths[0].endswith("plot.svg")
    assert Path(res1.plot_paths[0]).is_file()

    # Verify Git commit captured in experiments vault
    assert res1.git_commit is not None
    assert len(res1.git_commit) == 40
    show = subprocess.run(
        ["git", "-C", str(experiments_dir), "show", "--stat", "--oneline", res1.git_commit],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "script.py" in show.stdout
    assert "params.json" in show.stdout
    assert "metrics.json" in show.stdout
    assert "result.json" in show.stdout


def test_sandbox_runner_timeout_and_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = _make_settings(tmp_path)
    runner = SandboxRunner(settings)
    monkeypatch.setattr(runner, "_docker_image_available", lambda: False)

    # Timeout enforcement
    timeout_req = ExperimentRequest(
        mission_id="mission-timeout",
        title="sleep-too-long",
        code="import time\ntime.sleep(5)\n",
        timeout_sec=1,
    )
    res = runner.run(timeout_req)
    assert res.success is False
    assert res.exit_code == 124
    assert "timed out" in res.stderr.lower()

    # require_docker raises when Docker/image is unavailable
    docker_req = ExperimentRequest(
        mission_id="mission-docker",
        title="needs-docker",
        code="print('hi')\n",
        require_docker=True,
    )
    with pytest.raises(RuntimeError, match="require_docker=True"):
        runner.run(docker_req)

    # Path traversal rejected in extra_files and mission_id
    with pytest.raises(ValueError, match="Path traversal"):
        runner.run(
            ExperimentRequest(
                mission_id="mission-safe",
                title="bad-extra",
                code="print(1)",
                extra_files={"../escape.py": "x = 1"},
            )
        )
    with pytest.raises(ValueError, match="Invalid mission_id"):
        runner.run(
            ExperimentRequest(
                mission_id="../escape",
                title="bad-mission",
                code="print(1)",
            )
        )


def test_sandbox_docker_command_security_hardening(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    runner = SandboxRunner(settings)
    run_dir = tmp_path / "run_001"
    run_dir.mkdir()

    cmd_cpu = runner._build_docker_command(run_dir, memory_limit="8g", seed=42, use_gpu=False)
    assert "--rm" in cmd_cpu
    assert "--network" in cmd_cpu
    assert cmd_cpu[cmd_cpu.index("--network") + 1] == "none"
    assert "--read-only" in cmd_cpu
    assert "--cap-drop=ALL" in cmd_cpu
    assert "--security-opt=no-new-privileges:true" in cmd_cpu
    assert "--runtime=nvidia" not in cmd_cpu

    cmd_gpu = runner._build_docker_command(run_dir, memory_limit="16g", seed=7, use_gpu=True)
    assert "--cap-drop=ALL" in cmd_gpu
    assert "--security-opt=no-new-privileges:true" in cmd_gpu
    assert "--runtime=nvidia" in cmd_gpu
    assert "HOME=/tmp" in cmd_gpu
    import os

    if hasattr(os, "getuid") and os.getuid() != 0:
        assert "--user" in cmd_gpu
        assert cmd_gpu[cmd_gpu.index("--user") + 1] == f"{os.getuid()}:{os.getgid()}"


def test_sandbox_templates_compile_cleanly() -> None:
    assert len(EXPERIMENT_TEMPLATES) == 3
    for name, src in [
        ("sympy_verification", SYMPY_VERIFICATION_TEMPLATE),
        ("pytorch_optimizer", PYTORCH_OPTIMIZER_TEMPLATE),
        ("control_lqr_mpc", CONTROL_LQR_MPC_TEMPLATE),
    ]:
        assert get_template(name) == src
        compile(src, f"<template:{name}>", "exec")


# ---------------------------------------------------------------------------
# 4. OpenHandsAdapter tests
# ---------------------------------------------------------------------------


def test_openhands_workspace_path_traversal_guard(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    adapter = OpenHandsAdapter(settings)

    valid = adapter.resolve_workspace("mission-42", "pkg/control")
    expected_root = (settings.thor_data_dir / "workspaces" / "mission-42").resolve()
    assert valid == (expected_root / "pkg" / "control").resolve()

    # Reject invalid mission_id
    for bad_mission in ("../escape", "a/b", "a\\b", "", ".."):
        with pytest.raises(ValueError):
            adapter.resolve_workspace(bad_mission)

    # Reject traversing or absolute repo_subdir
    for bad_subdir in ("../other", "sub/../../escape", "/etc/passwd"):
        with pytest.raises(ValueError):
            adapter.resolve_workspace("mission-42", bad_subdir)

    # Reject symlink escaping mission root
    outside = tmp_path / "outside_secret"
    outside.mkdir()
    expected_root.mkdir(parents=True, exist_ok=True)
    symlink_path = expected_root / "escape_link"
    symlink_path.symlink_to(outside)
    with pytest.raises(ValueError, match="escapes mission root"):
        adapter.resolve_workspace("mission-42", "escape_link")


def test_openhands_adapter_offline_and_mocked_git_diff(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)

    # 1. Service offline returns structured error result
    def fail_handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused")

    offline_client = httpx.AsyncClient(transport=httpx.MockTransport(fail_handler))
    offline_adapter = OpenHandsAdapter(settings, http_client=offline_client, poll_interval_sec=0.01)
    offline_res = asyncio.run(
        offline_adapter.run_task(
            OpenHandsTask(
                mission_id="mission-oh",
                task_id="task-1",
                instruction="Fix LQR gain sign",
                repo_subdir="repo",
            )
        )
    )
    assert offline_res.status == "service_offline"
    assert "unavailable" in offline_res.summary.lower()

    # 2. Mocked submit + poll + real git diff capture
    workspace = offline_adapter.resolve_workspace("mission-oh", "repo")
    workspace.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init"], cwd=str(workspace), check=True, capture_output=True)
    target_file = workspace / "controller.py"
    target_file.write_text("GAIN = 1.0\n", encoding="utf-8")
    git_env = {
        "PATH": "/usr/bin:/bin",
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }
    subprocess.run(
        ["git", "-C", str(workspace), "add", "controller.py"],
        check=True,
        env=git_env,
        capture_output=True,
    )
    subprocess.run(
        ["git", "-C", str(workspace), "commit", "-m", "init"],
        check=True,
        env=git_env,
        capture_output=True,
    )

    poll_count = {"n": 0}

    def ok_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and str(request.url).endswith("/api/conversations"):
            return httpx.Response(200, json={"conversation_id": "conv-99", "status": "running"})
        if request.method == "GET" and str(request.url).endswith("/api/conversations/conv-99"):
            poll_count["n"] += 1
            if poll_count["n"] == 1:
                return httpx.Response(200, json={"status": "running"})
            # Simulate agent editing the file before finishing
            target_file.write_text("GAIN = 2.5\n", encoding="utf-8")
            return httpx.Response(
                200,
                json={
                    "status": "completed",
                    "summary": "Updated controller gain to 2.5",
                    "test_output": "1 passed",
                },
            )
        return httpx.Response(404)

    ok_client = httpx.AsyncClient(transport=httpx.MockTransport(ok_handler))
    ok_adapter = OpenHandsAdapter(settings, http_client=ok_client, poll_interval_sec=0.01)
    res = asyncio.run(
        ok_adapter.run_task(
            OpenHandsTask(
                mission_id="mission-oh",
                task_id="task-2",
                instruction="Tune GAIN to 2.5",
                repo_subdir="repo",
            )
        )
    )
    assert res.status == "completed"
    assert res.test_output == "1 passed"
    assert "controller.py" in res.changed_files
    assert "+GAIN = 2.5" in res.git_diff
