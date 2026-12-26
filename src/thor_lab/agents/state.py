"""LangGraph state schema for the Thor Research Lab multi-agent orchestrator."""

from __future__ import annotations

from typing import Any, TypedDict


class ResearchState(TypedDict, total=False):
    """Shared state passed across all specialist nodes in the research StateGraph."""

    mission_id: str
    title: str
    objective: str
    domain: str
    iteration: int
    max_iterations: int
    hypotheses: list[str]
    current_plan: str
    literature_context: list[dict[str, Any]]
    failed_history: list[dict[str, Any]]
    math_formulation: str
    experiment_code: str
    experiment_results: list[dict[str, Any]]
    verification_code: str
    verification_results: list[dict[str, Any]]
    critiques: list[str]
    needs_revision: bool
    pending_approval: dict[str, Any] | None
    approved: bool
    claims: list[dict[str, Any]]
    final_report: str
    trace: list[dict[str, Any]]
    # Execution metadata flags consumed by approval_gate and coding_experiment_agent
    config: dict[str, Any]
    use_gpu: bool
    use_openhands: bool


def make_initial_state(
    *,
    mission_id: str,
    title: str,
    objective: str,
    domain: str = "ml_cs_math",
    max_iterations: int = 5,
    config: dict[str, Any] | None = None,
) -> ResearchState:
    """Create a normalized initial ResearchState for starting a mission graph."""
    cfg = dict(config or {})
    return ResearchState(
        mission_id=mission_id,
        title=title,
        objective=objective,
        domain=domain,
        iteration=1,
        max_iterations=max_iterations,
        hypotheses=[],
        current_plan="",
        literature_context=[],
        failed_history=[],
        math_formulation="",
        experiment_code="",
        experiment_results=[],
        verification_code="",
        verification_results=[],
        critiques=[],
        needs_revision=False,
        pending_approval=None,
        approved=False,
        claims=[],
        final_report="",
        trace=[],
        config=cfg,
        use_gpu=bool(cfg.get("use_gpu", False)),
        use_openhands=bool(cfg.get("allow_openhands", False) and cfg.get("use_openhands", False)),
    )
