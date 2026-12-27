"""Tests for epistemic claim hygiene, LangGraph loop, approval gates, and FastAPI console."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from thor_lab.agents.epistemic import (
    ClaimRecord,
    EpistemicStatus,
    render_epistemic_report,
    validate_claim_promotion,
)
from thor_lab.agents.graph import (
    MockLLMClient,
    _extract_json_block,
    _extract_python_code,
)
from thor_lab.agents.loop_daemon import AutonomousLoopDaemon, MissionSpec
from thor_lab.agents.prompts import (
    ROLE_CODER,
    ROLE_MATH,
    ROLE_PRINCIPAL,
    ROLE_REVIEWER,
    ROLE_VERIFIER,
)
from thor_lab.config import Settings
from thor_lab.db.repository import LabRepository
from thor_lab.sandbox.runner import SandboxRunner
from thor_lab.web.api import create_web_app


def _make_test_settings(tmp_path: Path) -> Settings:
    data_dir = tmp_path / "thor-data"
    settings = Settings(
        thor_data_dir=data_dir,
        postgres_url=f"sqlite:///{tmp_path / 'thorlab_test.db'}",
        sqlite_fallback_path=tmp_path / "thorlab_test.db",
        allow_internet_literature=False,
    )
    settings.ensure_dirs()
    return settings


class _StubRetriever:
    """Minimal deterministic retriever stub returning a local passage."""

    async def retrieve(
        self, query: str, domain: str | None = None, top_k: int = 8
    ) -> dict[str, Any]:
        return {
            "query": query,
            "passages": [
                {
                    "id": "paper:nesterov-1983",
                    "title": "A method for unconstrained convex minimization problem",
                    "authors": ["Y. Nesterov"],
                    "year": 1983,
                    "text": "Optimal first-order rate O(1/k^2) for L-smooth convex functions.",
                }
            ],
        }


# ======================================================================
# 1. Epistemic Claim Hygiene & Report Rendering
# ======================================================================
def test_validate_claim_promotion_enforces_provenance_and_verification() -> None:
    # Missing provenance on PUBLISHED_FINDING -> downgraded to HYPOTHESIS
    c1 = ClaimRecord(
        statement="Momentum converges faster than vanilla GD on ill-conditioned quadratics.",
        status=EpistemicStatus.PUBLISHED_FINDING,
        confidence=0.92,
        provenance=[],
        verified=True,
    )
    res1 = validate_claim_promotion(c1)
    assert res1.status == EpistemicStatus.HYPOTHESIS
    assert res1.verified is False
    assert "missing required provenance" in res1.critique_notes.lower()

    # Missing provenance on COMPUTATIONAL_RESULT -> downgraded to HYPOTHESIS
    c2 = ClaimRecord(
        statement="Spectral radius is 0.81 under LQR feedback.",
        status=EpistemicStatus.COMPUTATIONAL_RESULT,
        confidence=0.88,
        provenance=["   "],
        verified=True,
    )
    res2 = validate_claim_promotion(c2)
    assert res2.status == EpistemicStatus.HYPOTHESIS
    assert res2.verified is False

    # Unverified MATHEMATICAL_DEDUCTION with provenance -> downgraded to HYPOTHESIS
    c3 = ClaimRecord(
        statement="Optimal step size alpha = 4 / (sqrt(L) + sqrt(mu))^2.",
        status=EpistemicStatus.MATHEMATICAL_DEDUCTION,
        confidence=0.9,
        provenance=["sympy:sha256:abcd1234"],
        verified=False,
    )
    res3 = validate_claim_promotion(c3)
    assert res3.status == EpistemicStatus.HYPOTHESIS
    assert "independent verification not passed" in res3.critique_notes.lower()

    # Verified COMPUTATIONAL_RESULT with run_id provenance -> preserved!
    c4 = ClaimRecord(
        statement="Damped gradient descent achieved optimality gap < 1e-6 in 50 steps.",
        status=EpistemicStatus.COMPUTATIONAL_RESULT,
        confidence=0.91,
        provenance=["run-001", "ver-001"],
        verified=True,
    )
    res4 = validate_claim_promotion(c4)
    assert res4.status == EpistemicStatus.COMPUTATIONAL_RESULT
    assert res4.verified is True
    assert res4.provenance == ["run-001", "ver-001"]


def test_render_epistemic_report_separates_verified_failed_and_citations() -> None:
    report = render_epistemic_report(
        mission={
            "id": "m-123",
            "title": "Quadratic Convergence Study",
            "objective": "Verify contraction rate.",
            "domain": "ml_cs_math",
            "status": "completed",
            "current_iteration": 2,
            "max_iterations": 3,
        },
        claims=[
            ClaimRecord(
                statement="Contraction factor matched analytical bound 0.6.",
                status=EpistemicStatus.COMPUTATIONAL_RESULT,
                confidence=0.93,
                provenance=["run-2"],
                verified=True,
            ),
            ClaimRecord(
                statement="Speculative scaling to non-convex nets.",
                status=EpistemicStatus.COMPUTATIONAL_RESULT,
                confidence=0.8,
                provenance=[],
                verified=False,
            ),
        ],
        experiments=[
            {
                "run_id": "run-1",
                "iteration": 1,
                "title": "Unstable step size",
                "success": False,
                "exit_code": 1,
                "stderr": "AssertionError: diverged",
            },
            {
                "run_id": "run-2",
                "iteration": 2,
                "title": "Corrected step size",
                "success": True,
                "exit_code": 0,
                "execution_mode": "local_subprocess",
                "duration_sec": 0.42,
                "code_sha256": "deadbeef12345678",
                "metrics": {"final_loss": 1.2e-9},
            },
        ],
        literature=[{"title": "Nesterov 1983", "authors": ["Y. Nesterov"], "year": 1983}],
        critiques=["Iteration 1 used alpha > 2/L causing divergence."],
    )
    assert "## Verified Findings & Deductions" in report
    assert "Contraction factor matched analytical bound 0.6." in report
    assert "## Hypotheses, Speculations & Downgraded Claims" in report
    assert "missing required provenance" in report.lower()
    assert "## Failed Experiments & Negative Results" in report
    assert "AssertionError: diverged" in report
    assert "## Literature & Citations" in report
    assert "Nesterov 1983" in report


# ======================================================================
# 2. End-to-End Multi-Iteration LangGraph Loop with Real SandboxRunner
# ======================================================================
@pytest.mark.asyncio
async def test_langgraph_loop_revises_after_seeded_flaw_and_persists_report(
    tmp_path: Path,
) -> None:
    settings = _make_test_settings(tmp_path)
    repo = LabRepository(settings=settings)
    sandbox = SandboxRunner(settings)

    def scripted_llm(role: str, system_prompt: str, user_prompt: str, call_idx: int) -> str:
        # Distinguish principal_researcher vs research_librarian (both use ROLE_PRINCIPAL)
        if role == ROLE_PRINCIPAL and "Epistemic Auditor" in system_prompt:
            return json.dumps(
                {
                    "claims": [
                        {
                            "statement": (
                                "Gradient descent with alpha = 2/(L+mu) on f(x)=5x^2+0.5y^2 "
                                "achieves residual < 1e-6 within 60 iterations."
                            ),
                            "status": "computational_result",
                            "confidence": 0.94,
                            "provenance": ["iter2-experiment", "iter2-verification"],
                            "verified": True,
                            "critique_notes": (
                                "Verified independently after fixing iteration 1 instability."
                            ),
                        },
                        {
                            "statement": (
                                "Unproven extrapolation to stochastic non-convex transformers."
                            ),
                            "status": "computational_result",
                            "confidence": 0.85,
                            "provenance": [],
                            "verified": False,
                        },
                    ]
                }
            )

        if role == ROLE_PRINCIPAL:
            return json.dumps(
                {
                    "hypotheses": [
                        (
                            "H1: Optimal step size alpha = 2/(L+mu) achieves "
                            "geometric convergence < 1e-6."
                        )
                    ],
                    "plan": (
                        "Test alpha=0.5 (seeded flawed step size)"
                        if call_idx == 1
                        else "Use corrected optimal step size alpha=2/(10+1)=2/11."
                    ),
                    "use_gpu": False,
                    "use_openhands": False,
                }
            )

        if role == ROLE_MATH:
            return (
                "For f(x, y) = 5 x^2 + 0.5 y^2, Hessian eigenvalues are L=10, mu=1. "
                "Stability requires alpha < 2/L = 0.2; optimal alpha* = 2/(L+mu) = 2/11."
            )

        if role == ROLE_CODER:
            if call_idx == 1:
                # Seeded flaw: alpha = 0.5 > 2/L = 0.2 -> diverges!
                return (
                    "```python\n"
                    "import json\n"
                    "x, y = 1.0, 1.0\n"
                    "alpha = 0.5\n"
                    "for _ in range(15):\n"
                    "    x -= alpha * (10.0 * x)\n"
                    "    y -= alpha * (1.0 * y)\n"
                    "loss = 5.0 * x * x + 0.5 * y * y\n"
                    "with open('metrics.json', 'w') as f:\n"
                    "    json.dump({'final_loss': loss, 'alpha': alpha}, f)\n"
                    "print('final_loss =', loss)\n"
                    "```\n"
                )
            # Iteration 2: corrected alpha = 2/11 -> converges cleanly!
            return (
                "```python\n"
                "import json\n"
                "x, y = 1.0, 1.0\n"
                "alpha = 2.0 / 11.0\n"
                "for _ in range(60):\n"
                "    x -= alpha * (10.0 * x)\n"
                "    y -= alpha * (1.0 * y)\n"
                "loss = 5.0 * x * x + 0.5 * y * y\n"
                "with open('metrics.json', 'w') as f:\n"
                "    json.dump({'final_loss': loss, 'alpha': alpha}, f)\n"
                "print('final_loss =', loss)\n"
                "```\n"
            )

        if role == ROLE_REVIEWER:
            if call_idx == 1:
                return json.dumps(
                    {
                        "critical_flaws": [
                            (
                                "Step size alpha=0.5 violates stability condition "
                                "alpha < 2/L = 0.2 and diverged."
                            )
                        ],
                        "minor_concerns": [],
                        "needs_revision": True,
                        "falsification_tests": [
                            "Verify loss < 1e-6 and stability spectral radius < 1."
                        ],
                    }
                )
            return json.dumps(
                {
                    "critical_flaws": [],
                    "minor_concerns": ["Consider checking multiple random initializations."],
                    "needs_revision": False,
                    "falsification_tests": [
                        "Check convergence from perturbed initial point (-3.5, 4.2)."
                    ],
                }
            )

        if role == ROLE_VERIFIER:
            if call_idx == 1:
                # Independent verifier catches the divergence and fails with AssertionError!
                return (
                    "```python\n"
                    "import json\n"
                    "alpha = 0.5\n"
                    "rho = max(abs(1.0 - alpha * 10.0), abs(1.0 - alpha * 1.0))\n"
                    "with open('metrics.json', 'w') as f:\n"
                    "    json.dump({'verified': False, 'spectral_radius': rho}, f)\n"
                    "assert rho < 1.0, f'Unstable spectral radius rho={rho}'\n"
                    "```\n"
                )
            # Iteration 2 independent verification with perturbed init & exact spectral check
            return (
                "```python\n"
                "import json\n"
                "alpha = 2.0 / 11.0\n"
                "rho = max(abs(1.0 - alpha * 10.0), abs(1.0 - alpha * 1.0))\n"
                "assert rho < 1.0\n"
                "x, y = -3.5, 4.2\n"
                "for _ in range(80):\n"
                "    x -= alpha * (10.0 * x)\n"
                "    y -= alpha * (1.0 * y)\n"
                "loss = 5.0 * x * x + 0.5 * y * y\n"
                "assert loss < 1e-6, f'Did not converge: {loss}'\n"
                "with open('metrics.json', 'w') as f:\n"
                "    json.dump(\n"
                "        {'verified': True, 'spectral_radius': rho, 'perturbed_loss': loss},\n"
                "        f,\n"
                "    )\n"
                "```\n"
            )

        return "{}"

    llm = MockLLMClient(handler=scripted_llm)
    daemon = AutonomousLoopDaemon(
        settings=settings,
        repo=repo,
        retriever=_StubRetriever(),
        sandbox=sandbox,
        llm_client=llm,
    )
    mission = daemon.enqueue_mission(
        MissionSpec(
            title="Quadratic Step-Size Stability Verification",
            objective="Derive and verify optimal GD step size for f(x,y)=5x^2+0.5y^2.",
            domain="ml_cs_math",
            max_iterations=3,
            auto_literature_search=False,
        )
    )

    final_state = await daemon.run_single_mission(mission["id"])

    # Verify it looped from iteration 1 (flawed) -> iteration 2 (fixed & verified)
    assert final_state["iteration"] == 2
    assert len(final_state["experiment_results"]) == 2
    assert len(final_state["verification_results"]) == 2
    assert final_state["verification_results"][0]["verified"] is False
    assert final_state["verification_results"][1]["verified"] is True

    # Verify DB persistence & epistemic downgrade rule on the unproven claim
    refreshed = repo.get_mission(mission["id"])
    assert refreshed is not None
    assert refreshed["status"] == "completed"
    assert refreshed["current_iteration"] == 2
    assert refreshed["final_report_md"] is not None
    assert "## Verified Findings & Deductions" in refreshed["final_report_md"]

    claims = repo.list_claims(mission_id=mission["id"])
    assert len(claims) == 2
    statuses = {c["status"] for c in claims}
    assert "computational_result" in statuses
    assert "hypothesis" in statuses  # Auto-downgraded unproven claim!

    # Verify report artifact file exists on disk
    report_file = settings.thor_data_dir / "artifacts" / mission["id"] / "report.md"
    assert report_file.exists()
    assert "Quadratic Step-Size Stability Verification" in report_file.read_text(encoding="utf-8")


# ======================================================================
# 3. Human Approval Gate Creation & Resume Flow
# ======================================================================
@pytest.mark.asyncio
async def test_human_approval_gate_pauses_and_resumes_upon_approval(tmp_path: Path) -> None:
    settings = _make_test_settings(tmp_path)
    repo = LabRepository(settings=settings)
    sandbox = SandboxRunner(settings)

    def simple_llm(role: str, system_prompt: str, user_prompt: str, call_idx: int) -> str:
        if role == ROLE_PRINCIPAL and "Epistemic Auditor" in system_prompt:
            return json.dumps(
                {
                    "claims": [
                        {
                            "statement": "Approved GPU/gated run completed with metric=1.0.",
                            "status": "computational_result",
                            "confidence": 0.9,
                            "provenance": ["approved-run"],
                            "verified": True,
                        }
                    ]
                }
            )
        if role == ROLE_PRINCIPAL:
            return json.dumps(
                {
                    "hypotheses": ["H1: Gated run succeeds after approval."],
                    "plan": "Execute gated GPU sweep.",
                    "use_gpu": True,
                    "use_openhands": False,
                }
            )
        if role == ROLE_MATH:
            return "Trivial analytical identity: 1 + 1 = 2."
        if role == ROLE_CODER:
            return (
                "```python\n"
                "import json\n"
                "with open('metrics.json', 'w') as f:\n"
                "    json.dump({'value': 1.0}, f)\n"
                "```\n"
            )
        if role == ROLE_REVIEWER:
            return json.dumps({"critical_flaws": [], "needs_revision": False})
        if role == ROLE_VERIFIER:
            return (
                "```python\n"
                "import json\n"
                "with open('metrics.json', 'w') as f:\n"
                "    json.dump({'verified': True}, f)\n"
                "```\n"
            )
        return "{}"

    daemon = AutonomousLoopDaemon(
        settings=settings,
        repo=repo,
        retriever=_StubRetriever(),
        sandbox=sandbox,
        llm_client=MockLLMClient(handler=simple_llm),
    )
    mission = daemon.enqueue_mission(
        MissionSpec(
            title="GPU-Gated Approval Test",
            objective="Verify approval gate pauses before execution.",
            domain="robotics_control",
            max_iterations=2,
            use_gpu=True,
            require_approval_for_gpu=True,
            auto_literature_search=False,
        )
    )

    # First run pauses at approval_gate without running any experiment
    paused_state = await daemon.run_single_mission(mission["id"])
    assert paused_state["approved"] is False
    assert paused_state["pending_approval"] is not None
    assert repo.list_experiments(mission_id=mission["id"]) == []
    assert repo.get_mission(mission["id"])["status"] == "awaiting_approval"

    approval_id = paused_state["pending_approval"]["id"]
    decided = daemon.decide_approval(
        approval_id, decision="approved", reviewer_note="Approved for Thor"
    )
    assert decided is not None
    assert decided["decision"] == "approved"
    assert repo.get_mission(mission["id"])["status"] == "queued"

    # Second run sees the approval and completes end-to-end!
    completed_state = await daemon.run_single_mission(mission["id"])
    assert completed_state["approved"] is True
    assert repo.get_mission(mission["id"])["status"] == "completed"
    assert len(repo.list_experiments(mission_id=mission["id"])) == 2  # experiment + verifier


# ======================================================================
# 4. Mission Manifest YAML Validation
# ======================================================================
def test_mission_yaml_manifests_load_cleanly() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    ml_spec = MissionSpec.from_yaml(repo_root / "missions" / "ml_optimizer_study.yaml")
    rob_spec = MissionSpec.from_yaml(repo_root / "missions" / "robotics_mpc_lqr_study.yaml")

    assert ml_spec.domain == "ml_cs_math"
    assert ml_spec.max_iterations >= 1
    assert rob_spec.domain == "robotics_control"
    assert rob_spec.max_iterations >= 1


# ======================================================================
# 5. FastAPI Research Console Endpoints
# ======================================================================
def test_fastapi_endpoints_missions_approvals_claims_and_artifacts(tmp_path: Path) -> None:
    settings = _make_test_settings(tmp_path)
    repo = LabRepository(settings=settings)
    app = create_web_app(settings=settings, repo=repo)
    client = TestClient(app)

    # /api/health
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    # /api/telemetry
    telemetry = client.get("/api/telemetry")
    assert telemetry.status_code == 200
    t_data = telemetry.json()
    assert "memory" in t_data
    assert "gpu" in t_data
    assert "router" in t_data

    # POST /api/missions & GET /api/missions
    create_resp = client.post(
        "/api/missions",
        json={
            "title": "LQR vs MPC Cart-Pole",
            "objective": "Compare DARE LQR against constrained MPC.",
            "domain": "robotics_control",
            "max_iterations": 3,
            "run_now": False,
        },
    )
    assert create_resp.status_code == 201
    mission_id = create_resp.json()["mission"]["id"]

    list_resp = client.get("/api/missions")
    assert list_resp.status_code == 200
    assert any(m["id"] == mission_id for m in list_resp.json()["missions"])

    # Seed an approval, claim, and experiment artifact directly to verify API endpoints
    ap = repo.create_approval(
        mission_id=mission_id,
        iteration=1,
        action_type="gpu_experiment_sweep",
        description="Run MuJoCo batch sweep on Thor GPU",
        payload_json={"use_gpu": True},
    )
    repo.record_claim(
        mission_id=mission_id,
        statement="Closed-loop spectral radius < 1 verified.",
        status="computational_result",
        iteration=1,
        confidence=0.95,
        provenance_json=["run-plot-1"],
        verified=True,
    )
    art_dir = settings.thor_data_dir / "experiments" / mission_id / "run-plot-1"
    art_dir.mkdir(parents=True, exist_ok=True)
    plot_file = art_dir / "trajectory.png"
    plot_file.write_bytes(b"\x89PNG\r\n\x1a\nfake-png-bytes")
    repo.record_experiment(
        mission_id=mission_id,
        run_id="run-plot-1",
        iteration=1,
        title="Cart-pole trajectory",
        success=True,
        exit_code=0,
        artifact_dir=str(art_dir),
        metrics_json={"settling_time_sec": 1.42},
        plot_paths_json=[str(plot_file)],
    )

    # GET /api/approvals & POST /api/approvals/{id}/decide
    aps_resp = client.get(f"/api/approvals?mission_id={mission_id}&decision=pending")
    assert aps_resp.status_code == 200
    assert len(aps_resp.json()["approvals"]) == 1

    decide_resp = client.post(
        f"/api/approvals/{ap['id']}/decide",
        json={"decision": "approved", "reviewer_note": "Looks safe", "auto_resume": False},
    )
    assert decide_resp.status_code == 200
    assert decide_resp.json()["approval"]["decision"] == "approved"

    # GET /api/claims with filter
    claims_resp = client.get(f"/api/claims?mission_id={mission_id}&status=computational_result")
    assert claims_resp.status_code == 200
    assert len(claims_resp.json()["claims"]) == 1

    # GET /api/experiments & GET /api/artifacts/{run_id}/{filename}
    exp_resp = client.get(f"/api/experiments?mission_id={mission_id}")
    assert exp_resp.status_code == 200
    exps = exp_resp.json()["experiments"]
    assert len(exps) == 1
    assert exps[0]["plot_urls"] == ["/api/artifacts/run-plot-1/trajectory.png"]

    art_resp = client.get("/api/artifacts/run-plot-1/trajectory.png")
    assert art_resp.status_code == 200
    assert art_resp.content.startswith(b"\x89PNG")

    # Security check: block disallowed extensions / traversal
    bad_ext = client.get("/api/artifacts/run-plot-1/script.py")
    assert bad_ext.status_code == 403
    bad_id = client.get("/api/artifacts/..bad/trajectory.png")
    assert bad_id.status_code in (400, 404)

    # GET /api/missions/{id} & POST /api/missions/{id}/pause
    detail_resp = client.get(f"/api/missions/{mission_id}")
    assert detail_resp.status_code == 200
    assert detail_resp.json()["mission"]["id"] == mission_id

    pause_resp = client.post(f"/api/missions/{mission_id}/pause")
    assert pause_resp.status_code == 200
    assert pause_resp.json()["mission"]["status"] == "paused"


# ======================================================================
# 6. Hardened Extraction, Self-Repair, Resume & Concurrency Tests
# ======================================================================
def test_extract_python_code_strips_thinking_dedents_and_picks_complete_script() -> None:
    qwen_output = (
        "<think>\n"
        "Let me sketch an early broken draft:\n"
        "```python\n"
        "import os\n"
        "def broken(:\n"
        "```\n"
        "</think>\n"
        "Here is the structure:\n"
        "1. Required imports:\n"
        "    ```python\n"
        "    import os\n"
        "    import sys\n"
        "    import json\n"
        "    import math\n"
        "    import time\n"
        "    import random\n"
        "    import pathlib\n"
        "    import itertools\n"
        "    import functools\n"
        "    import statistics\n"
        "    import collections\n"
        "    import dataclasses\n"
        "    import typing\n"
        "    import hashlib\n"
        "    ```\n"
        "2. Full runnable experiment script:\n"
        "    ```python\n"
        "    import json\n"
        "    import math\n"
        "    import os\n"
        "\n"
        "    def run_lqr_check():\n"
        "        os.makedirs('artifacts', exist_ok=True)\n"
        "        x = 1.0\n"
        "        gain = 0.45\n"
        "        history = []\n"
        "        for step in range(25):\n"
        "            u = -gain * x\n"
        "            x = 0.9 * x + 0.5 * u\n"
        "            history.append(x)\n"
        "        final_abs = abs(history[-1])\n"
        "        assert math.isfinite(final_abs)\n"
        "        metrics = {'final_abs': final_abs, 'steps': len(history)}\n"
        "        with open('metrics.json', 'w', encoding='utf-8') as f:\n"
        "            json.dump(metrics, f)\n"
        "        return metrics\n"
        "\n"
        "    if __name__ == '__main__':\n"
        "        print(run_lqr_check())\n"
        "    ```\n"
    )
    extracted = _extract_python_code(qwen_output)
    assert "def run_lqr_check():" in extracted
    assert "def broken(" not in extracted
    assert not extracted.startswith(" ")
    # Must parse cleanly with zero leading block indentation
    ast.parse(extracted)


def test_extract_json_block_skips_thinking_and_prompt_placeholders() -> None:
    response = (
        "<think>\n"
        'Draft JSON: {"hypotheses": ["H0: draft"], "plan": "draft"}\n'
        "</think>\n"
        "Recall the requested schema:\n"
        "```json\n"
        "{\n"
        '  "hypotheses": ["H1: ...", "H2: ..."],\n'
        '  "plan": "Concrete experiment plan for this iteration...",\n'
        '  "use_gpu": false,\n'
        '  "use_openhands": false\n'
        "}\n"
        "```\n"
        "Now my actual plan:\n"
        "```json\n"
        "{\n"
        '  "hypotheses": [\n'
        '    "H1: DARE-based LQR stabilizes cart-pole with spectral radius < 0.95."\n'
        "  ],\n"
        '  "plan": "Discretize cart-pole via cont2discrete and solve DARE with SciPy.",\n'
        '  "use_gpu": false,\n'
        '  "use_openhands": false\n'
        "}\n"
        "```\n"
    )
    parsed = _extract_json_block(response)
    assert parsed is not None
    assert parsed["hypotheses"] == [
        "H1: DARE-based LQR stabilizes cart-pole with spectral radius < 0.95."
    ]
    assert "cont2discrete" in parsed["plan"]


@pytest.mark.asyncio
async def test_coding_experiment_agent_one_shot_self_repair(tmp_path: Path) -> None:
    settings = _make_test_settings(tmp_path)
    repo = LabRepository(settings=settings)
    sandbox = SandboxRunner(settings)

    coder_prompts: list[str] = []

    def repair_llm(role: str, system_prompt: str, user_prompt: str, call_idx: int) -> str:
        if role == ROLE_PRINCIPAL and "Epistemic Auditor" in system_prompt:
            return json.dumps(
                {
                    "claims": [
                        {
                            "statement": "Self-repaired experiment succeeded in iteration 1.",
                            "status": "computational_result",
                            "confidence": 0.92,
                            "provenance": ["repaired-run"],
                            "verified": True,
                        }
                    ]
                }
            )
        if role == ROLE_PRINCIPAL:
            return json.dumps(
                {
                    "hypotheses": ["H1: Baseline control converges."],
                    "plan": "Run discrete control baseline.",
                    "use_gpu": False,
                    "use_openhands": False,
                }
            )
        if role == ROLE_MATH:
            return "Discrete scalar system x_{k+1} = 0.5 x_k is Schur stable."
        if role == ROLE_CODER:
            coder_prompts.append(user_prompt)
            if call_idx == 1:
                # Broken script with a NameError typo -> triggers 1-shot runtime self-repair
                return (
                    "```python\n"
                    "import json\n"
                    "res = verify_jepra_control_baseline()\n"
                    "with open('metrics.json', 'w') as f:\n"
                    "    json.dump({'value': res}, f)\n"
                    "```\n"
                )
            # Repaired script on retry
            return (
                "```python\n"
                "import json\n"
                "def verify_jepa_control_baseline():\n"
                "    return 0.125\n"
                "res = verify_jepa_control_baseline()\n"
                "with open('metrics.json', 'w') as f:\n"
                "    json.dump({'value': res}, f)\n"
                "```\n"
            )
        if role == ROLE_REVIEWER:
            return json.dumps({"critical_flaws": [], "needs_revision": False})
        if role == ROLE_VERIFIER:
            return (
                "```python\n"
                "import json\n"
                "with open('metrics.json', 'w') as f:\n"
                "    json.dump({'verified': True}, f)\n"
                "```\n"
            )
        return "{}"

    daemon = AutonomousLoopDaemon(
        settings=settings,
        repo=repo,
        retriever=_StubRetriever(),
        sandbox=sandbox,
        llm_client=MockLLMClient(handler=repair_llm),
    )
    mission = daemon.enqueue_mission(
        MissionSpec(
            title="Self-Repair Typo Test",
            objective="Ensure coding_experiment_agent repairs NameError in 1 shot.",
            domain="robotics_control",
            max_iterations=2,
            auto_literature_search=False,
        )
    )

    final_state = await daemon.run_single_mission(mission["id"])

    # Completed in iteration 1 after automatic 1-shot self-repair!
    assert final_state["iteration"] == 1
    assert len(coder_prompts) == 2
    assert "NameError" in coder_prompts[1]
    assert "verify_jepra_control_baseline" in coder_prompts[1]
    assert final_state["experiment_results"][-1]["success"] is True
    assert final_state["experiment_results"][-1]["metrics"]["value"] == pytest.approx(0.125)
    # Both attempt 1 (failed) and attempt 2 (repaired) + verifier persisted in DB
    all_exps = repo.list_experiments(mission_id=mission["id"])
    assert len(all_exps) == 3
    assert any(not e["success"] for e in all_exps)
    assert any(e["success"] and e["metrics_json"].get("value") == 0.125 for e in all_exps)


@pytest.mark.asyncio
async def test_approval_gate_resume_skips_steps_one_to_three(tmp_path: Path) -> None:
    settings = _make_test_settings(tmp_path)
    repo = LabRepository(settings=settings)
    sandbox = SandboxRunner(settings)

    seen_coder_prompts: list[str] = []

    def tracking_llm(role: str, system_prompt: str, user_prompt: str, call_idx: int) -> str:
        if role == ROLE_PRINCIPAL and "Epistemic Auditor" in system_prompt:
            return json.dumps(
                {
                    "claims": [
                        {
                            "statement": "Resumed run bypassed steps 1-3 cleanly.",
                            "status": "computational_result",
                            "confidence": 0.95,
                            "provenance": ["resumed-run"],
                            "verified": True,
                        }
                    ]
                }
            )
        if role == ROLE_PRINCIPAL:
            return json.dumps(
                {
                    "hypotheses": ["H1: Resumed state preserves plan and math formulation."],
                    "plan": "UNIQUE_PRE_GATE_PLAN_TOKEN_42",
                    "use_gpu": True,
                    "use_openhands": False,
                }
            )
        if role == ROLE_MATH:
            return "UNIQUE_MATH_FORMULATION_TOKEN_99"
        if role == ROLE_CODER:
            seen_coder_prompts.append(user_prompt)
            return (
                "```python\n"
                "import json\n"
                "with open('metrics.json', 'w') as f:\n"
                "    json.dump({'ok': True}, f)\n"
                "```\n"
            )
        if role == ROLE_REVIEWER:
            return json.dumps({"critical_flaws": [], "needs_revision": False})
        if role == ROLE_VERIFIER:
            return (
                "```python\n"
                "import json\n"
                "with open('metrics.json', 'w') as f:\n"
                "    json.dump({'verified': True}, f)\n"
                "```\n"
            )
        return "{}"

    llm = MockLLMClient(handler=tracking_llm)
    daemon = AutonomousLoopDaemon(
        settings=settings,
        repo=repo,
        retriever=_StubRetriever(),
        sandbox=sandbox,
        llm_client=llm,
    )
    mission = daemon.enqueue_mission(
        MissionSpec(
            title="Approval Resume Skip Test",
            objective="Verify resuming after approval skips steps 1-3.",
            domain="robotics_control",
            max_iterations=2,
            use_gpu=True,
            require_approval_for_gpu=True,
            auto_literature_search=False,
        )
    )

    paused_state = await daemon.run_single_mission(mission["id"])
    assert paused_state["approved"] is False
    approval = paused_state["pending_approval"]
    assert approval is not None
    assert "resume_state" in (approval.get("payload_json") or {})

    pre_resume_nodes = [it["node_name"] for it in repo.list_iterations(mission["id"])]
    assert pre_resume_nodes == [
        "principal_researcher",
        "literature_scout",
        "math_control_specialist",
        "approval_gate",
    ]

    daemon.decide_approval(approval["id"], decision="approved", reviewer_note="Proceed")
    completed_state = await daemon.run_single_mission(mission["id"])
    assert completed_state["approved"] is True
    assert repo.get_mission(mission["id"])["status"] == "completed"

    # Steps 1-3 MUST NOT have re-run after approval!
    all_nodes = [it["node_name"] for it in repo.list_iterations(mission["id"])]
    assert all_nodes.count("principal_researcher") == 1
    assert all_nodes.count("literature_scout") == 1
    assert all_nodes.count("math_control_specialist") == 1
    # Immediately after the paused approval_gate, resume jumped straight to approval_gate -> coder
    assert all_nodes[4:6] == ["approval_gate", "coding_experiment_agent"]
    # Hydrated pre-gate plan and math formulation were preserved for coding_experiment_agent
    assert len(seen_coder_prompts) == 1
    assert "UNIQUE_PRE_GATE_PLAN_TOKEN_42" in seen_coder_prompts[0]
    assert "UNIQUE_MATH_FORMULATION_TOKEN_99" in seen_coder_prompts[0]


def test_post_missions_persists_allow_openhands_and_single_executor_claim(tmp_path: Path) -> None:
    settings = _make_test_settings(tmp_path)
    repo = LabRepository(settings=settings)
    daemon = AutonomousLoopDaemon(settings=settings, repo=repo)
    app = create_web_app(settings=settings, repo=repo, daemon=daemon)
    client = TestClient(app)

    # Telemetry exposes OpenHands reachability
    telemetry = client.get("/api/telemetry")
    assert telemetry.status_code == 200
    assert "openhands" in telemetry.json()
    assert isinstance(telemetry.json()["openhands"]["online"], bool)

    # POST /api/missions persists allow_openhands=True and stays queued (no web-vs-daemon race)
    resp = client.post(
        "/api/missions",
        json={
            "title": "OpenHands Repo Mission",
            "objective": "Refactor controller module with unit tests.",
            "domain": "robotics_control",
            "max_iterations": 2,
            "allow_openhands": True,
            "run_now": True,
        },
    )
    assert resp.status_code == 201
    mission = resp.json()["mission"]
    assert mission["config_json"]["allow_openhands"] is True
    assert mission["status"] == "queued"

    # Explicit POST /api/missions/{id}/run leaves status queued when run_missions_in_process=False
    run_resp = client.post(f"/api/missions/{mission['id']}/run")
    assert run_resp.status_code == 200
    assert run_resp.json()["status"] == "queued"

    # Atomic DB claim succeeds once and rejects concurrent second executor
    first_claim = daemon.claim_mission_for_run(mission["id"])
    assert first_claim is not None
    assert first_claim["status"] == "running"
    second_claim = daemon.claim_mission_for_run(mission["id"])
    assert second_claim is None
