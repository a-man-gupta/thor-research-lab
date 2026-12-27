"""LangGraph Multi-Agent Scientific Research Orchestrator for Thor Research Lab."""

from __future__ import annotations

import ast
import asyncio
import hashlib
import inspect
import json
import logging
import re
import textwrap
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import httpx
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from thor_lab.agents.epistemic import (
    ClaimRecord,
    EpistemicStatus,
    render_epistemic_report,
    validate_claim_promotion,
)
from thor_lab.agents.prompts import (
    ROLE_CODER,
    ROLE_MATH,
    ROLE_PRINCIPAL,
    ROLE_REVIEWER,
    ROLE_VERIFIER,
    get_system_prompt,
)
from thor_lab.agents.state import ResearchState
from thor_lab.config import Settings

logger = logging.getLogger(__name__)

EventCallback = Callable[[dict[str, Any]], Awaitable[None] | None]


@runtime_checkable
class LLMClient(Protocol):
    """Protocol for role-routed LLM completions."""

    async def complete(
        self,
        role: str,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.2,
        max_tokens: int = 4096,
    ) -> str:
        """Execute a chat completion for a specific specialist role alias."""
        ...


class RouterLLMClient:
    """Async OpenAI-compatible client targeting the local Thor Model Router."""

    def __init__(
        self,
        router_url: str = "http://127.0.0.1:8080/v1",
        *,
        api_key: str = "thor-local",
        timeout_sec: float = 300.0,
    ) -> None:
        self.router_url = router_url.rstrip("/")
        self.api_key = api_key
        self.timeout_sec = timeout_sec

    async def complete(
        self,
        role: str,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.2,
        max_tokens: int = 4096,
    ) -> str:
        url = f"{self.router_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": role,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        timeout = httpx.Timeout(connect=10.0, read=self.timeout_sec, write=60.0, pool=10.0)
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(url, headers=headers, json=payload)
            if resp.status_code >= 400:
                detail = ""
                try:
                    err_body = resp.json()
                    if isinstance(err_body, dict) and err_body.get("detail"):
                        detail = str(err_body["detail"])
                except ValueError:
                    detail = resp.text.strip()[:300]
                if detail:
                    raise RuntimeError(
                        f"Router returned HTTP {resp.status_code} for {url} "
                        f"(model={role}): {detail}"
                    )
            resp.raise_for_status()
            data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            return ""
        message = choices[0].get("message") or {}
        return str(message.get("content") or "")


class MockLLMClient:
    """Deterministic LLMClient for unit/integration tests and dry runs."""

    def __init__(
        self,
        handler: Callable[[str, str, str, int], str] | None = None,
        responses: dict[str, list[str]] | None = None,
    ) -> None:
        self._handler = handler
        self._responses: dict[str, list[str]] = {k: list(v) for k, v in (responses or {}).items()}
        self.calls: list[dict[str, Any]] = []
        self._role_counts: dict[str, int] = {}

    async def complete(
        self,
        role: str,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.2,
        max_tokens: int = 4096,
    ) -> str:
        call_idx = self._role_counts.get(role, 0) + 1
        self._role_counts[role] = call_idx
        self.calls.append(
            {
                "role": role,
                "call_idx": call_idx,
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
        )
        if self._handler is not None:
            result = self._handler(role, system_prompt, user_prompt, call_idx)
            if inspect.isawaitable(result):
                return str(await result)
            return str(result)
        queue = self._responses.get(role)
        if queue:
            return queue.pop(0) if len(queue) > 1 else queue[0]
        return "{}"


_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_FENCED_BLOCK_RE = re.compile(r"```([a-zA-Z0-9_-]*)\s*\n(.*?)```", flags=re.DOTALL)
_REPAIRABLE_RUNTIME_ERROR_RE = re.compile(
    r"\b("
    r"SyntaxError|IndentationError|TabError|"
    r"NameError|TypeError|ValueError|ImportError|ModuleNotFoundError|AttributeError"
    r")\b"
)
_PYTHON_FENCE_TAGS = frozenset({"python", "py", "python3"})


class _GraphResearchState(ResearchState, total=False):
    """Internal ResearchState extension supporting direct approval-gate resume."""

    resume_at_approval: bool


def _strip_thinking(text: str) -> str:
    """Remove model `<think>...</think>` reasoning blocks before parsing output."""
    if not text:
        return ""
    return _THINK_BLOCK_RE.sub("", text)


def _is_placeholder_json(obj: dict[str, Any]) -> bool:
    """Detect echoed prompt-template JSON blocks containing placeholder ellipses."""
    hyps = obj.get("hypotheses")
    if isinstance(hyps, list) and hyps:
        if all(
            isinstance(h, str)
            and (
                h.strip() == "..."
                or h.strip().endswith("...")
                or bool(re.fullmatch(r"H\d+:\s*\.{2,}", h.strip()))
            )
            for h in hyps
        ):
            return True
    plan = obj.get("plan")
    if isinstance(plan, str) and plan.strip() == "Concrete experiment plan for this iteration...":
        return True
    flaws = obj.get("critical_flaws")
    if isinstance(flaws, list) and flaws and all(
        isinstance(f, str) and f.strip() == "..." for f in flaws
    ):
        return True
    claims = obj.get("claims")
    if isinstance(claims, list) and claims and all(
        isinstance(c, dict) and str(c.get("statement") or "").strip() == "..."
        for c in claims
    ):
        return True
    return False


def _extract_balanced_json_spans(text: str) -> list[tuple[int, int]]:
    """Return balanced `{...}` spans (start, end_inclusive) ordered from last to first."""
    spans: list[tuple[int, int]] = []
    stack: list[int] = []
    in_string = False
    escape = False

    for idx, ch in enumerate(text):
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            stack.append(idx)
        elif ch == "}" and stack:
            start = stack.pop()
            spans.append((start, idx))

    # Visit latest-ending (and outermost before inner) objects first
    spans.sort(key=lambda pair: (pair[1], pair[1] - pair[0]), reverse=True)
    return spans


def _extract_json_block(text: str) -> dict[str, Any] | None:
    """Extract the final non-placeholder JSON object from a response, stripping thinking traces."""
    cleaned = _strip_thinking(text)
    if not cleaned.strip():
        return None

    placeholder_fallback: dict[str, Any] | None = None

    # 1. Try fenced blocks from last to first
    fenced_blocks = _FENCED_BLOCK_RE.findall(cleaned)
    for tag, body in reversed(fenced_blocks):
        tag_lower = tag.strip().lower()
        if tag_lower not in ("", "json"):
            continue
        candidate = textwrap.dedent(body).strip()
        if not candidate.startswith("{"):
            continue
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            if _is_placeholder_json(parsed):
                if placeholder_fallback is None:
                    placeholder_fallback = parsed
                continue
            return parsed

    # 2. Try balanced `{...}` candidates from last to first
    for start, end in _extract_balanced_json_spans(cleaned):
        try:
            parsed = json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            if _is_placeholder_json(parsed):
                if placeholder_fallback is None:
                    placeholder_fallback = parsed
                continue
            return parsed

    return placeholder_fallback


def _is_valid_python(code: str) -> bool:
    """Return True iff `code` parses cleanly with Python's AST."""
    if not code.strip():
        return False
    try:
        ast.parse(code)
        return True
    except SyntaxError:
        return False


def _extract_python_code(text: str) -> str:
    """Extract executable Python source from fenced blocks, stripping thinking & dedenting."""
    cleaned = _strip_thinking(text)
    if not cleaned.strip():
        return ""

    raw_blocks = _FENCED_BLOCK_RE.findall(cleaned)
    py_candidates: list[tuple[int, str, bool]] = []
    untagged_candidates: list[tuple[int, str, bool]] = []

    for idx, (tag, body) in enumerate(raw_blocks):
        tag_lower = tag.strip().lower()
        dedented = textwrap.dedent(body).strip()
        if not dedented:
            continue
        if tag_lower in _PYTHON_FENCE_TAGS:
            py_candidates.append((idx, dedented, _is_valid_python(dedented)))
        elif tag_lower == "":
            untagged_candidates.append((idx, dedented, _is_valid_python(dedented)))

    def _select_best(candidates: list[tuple[int, str, bool]]) -> str | None:
        valid = [c for c in candidates if c[2]]
        if valid:
            # Prefer largest syntactically valid script (breaks ties in favor of latest block)
            best = max(valid, key=lambda c: (len(c[1].splitlines()), len(c[1]), c[0]))
            return best[1]
        return None

    best_py = _select_best(py_candidates)
    if best_py is not None:
        return best_py + "\n"

    best_untagged = _select_best(untagged_candidates)
    if best_untagged is not None:
        return best_untagged + "\n"

    # Fall back to best/largest unparsed explicit Python block so 1-shot syntax repair can fix it
    if py_candidates:
        best_raw = max(py_candidates, key=lambda c: (len(c[1].splitlines()), len(c[1]), c[0]))
        return best_raw[1] + "\n"
    if untagged_candidates:
        best_raw = max(
            untagged_candidates, key=lambda c: (len(c[1].splitlines()), len(c[1]), c[0])
        )
        return best_raw[1] + "\n"

    return textwrap.dedent(cleaned).strip() + "\n"


def _detect_repairable_runtime_error(stderr: str) -> str | None:
    """Return error class name if stderr shows a repairable Python syntax/runtime typo."""
    if not stderr:
        return None
    match = _REPAIRABLE_RUNTIME_ERROR_RE.search(stderr)
    return match.group(1) if match else None


def _utc_iso() -> str:
    return datetime.now(UTC).isoformat()


def _serialize_result(result: Any) -> dict[str, Any]:
    """Convert an ExperimentResult (Pydantic/dataclass/dict) into a plain dict."""
    if isinstance(result, dict):
        data = dict(result)
    elif hasattr(result, "model_dump"):
        data = result.model_dump(mode="json")
    elif hasattr(result, "__dict__"):
        data = {k: v for k, v in vars(result).items() if not k.startswith("_")}
    else:
        data = {"raw": str(result)}

    # Normalize Path objects into strings for JSON serialization
    if "artifact_dir" in data and data["artifact_dir"] is not None:
        data["artifact_dir"] = str(data["artifact_dir"])
    if "plot_paths" in data and isinstance(data["plot_paths"], list):
        data["plot_paths"] = [str(p) for p in data["plot_paths"]]
    return data


def _build_default_checkpointer(settings: Settings) -> Any:
    """Return PostgresSaver when reachable, otherwise gracefully fall back to MemorySaver."""
    pg_url = getattr(settings, "postgres_url", "") or ""
    if pg_url.startswith("postgresql"):
        try:
            import psycopg
            from langgraph.checkpoint.postgres import PostgresSaver  # type: ignore[import-not-found]

            conn_str = pg_url.replace("postgresql+psycopg://", "postgresql://")
            conn = psycopg.connect(conn_str, autocommit=True, connect_timeout=2)
            saver = PostgresSaver(conn)
            saver.setup()
            logger.info("Using LangGraph PostgresSaver checkpointer.")
            return saver
        except Exception as exc:
            logger.debug("PostgresSaver unavailable (%s); falling back to MemorySaver.", exc)
    return MemorySaver()


async def _maybe_await(value: Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value


async def _run_in_sandbox(
    sandbox: Any,
    *,
    mission_id: str,
    iteration: int,
    title: str,
    code: str,
    params: dict[str, Any] | None = None,
    seed: int = 42,
    use_gpu: bool = False,
) -> dict[str, Any]:
    """Execute code via SandboxRunner.run(ExperimentRequest(...)) supporting sync or async."""
    from thor_lab.sandbox.runner import ExperimentRequest

    req = ExperimentRequest(
        mission_id=mission_id,
        iteration=iteration,
        title=title,
        code=code,
        params=dict(params or {}),
        seed=seed,
        use_gpu=use_gpu,
    )
    run_fn = sandbox.run
    if inspect.iscoroutinefunction(run_fn):
        res = await run_fn(req)
    else:
        res = await asyncio.to_thread(run_fn, req)
    return _serialize_result(res)


def _persist_experiment(
    repo: Any,
    mission_id: str,
    iteration: int,
    title: str,
    result_dict: dict[str, Any],
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Persist an experiment result into LabRepository."""
    stdout = str(result_dict.get("stdout") or "")
    stderr = str(result_dict.get("stderr") or "")
    return repo.record_experiment(
        mission_id=mission_id,
        run_id=result_dict.get("run_id"),
        iteration=iteration,
        title=title,
        success=bool(result_dict.get("success", False)),
        exit_code=int(result_dict.get("exit_code", 0 if result_dict.get("success") else 1)),
        execution_mode=str(result_dict.get("execution_mode") or "subprocess"),
        duration_sec=float(result_dict.get("duration_sec") or 0.0),
        code_sha256=str(result_dict.get("code_sha256") or ""),
        git_commit=result_dict.get("git_commit"),
        artifact_dir=str(result_dict.get("artifact_dir") or ""),
        params_json=dict(params or {}),
        metrics_json=dict(result_dict.get("metrics") or {}),
        stdout_tail=stdout[-4000:],
        stderr_tail=stderr[-4000:],
        plot_paths_json=list(result_dict.get("plot_paths") or []),
    )


def _normalize_literature_items(bundle: Any) -> list[dict[str, Any]]:
    """Normalize a RetrievalBundle or list of hits into plain dicts."""
    if bundle is None:
        return []
    raw_items: list[Any] = []
    if isinstance(bundle, list):
        raw_items = bundle
    elif isinstance(bundle, dict):
        for key in ("passages", "hits", "results", "documents", "items"):
            if isinstance(bundle.get(key), list):
                raw_items.extend(bundle[key])
        if not raw_items and bundle:
            raw_items = [bundle]
    else:
        for attr in ("passages", "hits", "results", "chunks", "items", "papers"):
            val = getattr(bundle, attr, None)
            if isinstance(val, list):
                raw_items.extend(val)

    normalized: list[dict[str, Any]] = []
    for item in raw_items:
        if isinstance(item, dict):
            normalized.append(dict(item))
        elif hasattr(item, "model_dump"):
            normalized.append(item.model_dump(mode="json"))
        elif hasattr(item, "__dict__"):
            normalized.append({k: v for k, v in vars(item).items() if not k.startswith("_")})
        else:
            normalized.append({"title": str(item), "text": str(item)})
    return normalized


def build_research_graph(
    settings: Settings,
    repo: Any,
    retriever: Any,
    sandbox: Any,
    llm_client: LLMClient,
    openhands: Any | None = None,
    checkpointer: Any | None = None,
    *,
    connectors: Any | None = None,
    ingestion: Any | None = None,
    event_callback: EventCallback | None = None,
) -> Any:
    """Build and compile the LangGraph multi-agent research StateGraph."""

    async def emit(
        mission_id: str,
        iteration: int,
        node_name: str,
        event_type: str,
        summary: str,
        payload: dict[str, Any] | None = None,
    ) -> None:
        if event_callback is None:
            return
        event = {
            "timestamp": _utc_iso(),
            "mission_id": mission_id,
            "iteration": iteration,
            "node": node_name,
            "event": event_type,
            "summary": summary,
            "payload": payload or {},
        }
        try:
            await _maybe_await(event_callback(event))
        except Exception as exc:
            logger.debug("Event callback failed: %s", exc)

    def append_trace(
        state: ResearchState, node_name: str, summary: str, extra: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        trace = list(state.get("trace") or [])
        entry: dict[str, Any] = {
            "timestamp": _utc_iso(),
            "iteration": state.get("iteration", 1),
            "node": node_name,
            "summary": summary,
        }
        if extra:
            entry.update(extra)
        trace.append(entry)
        return trace

    async def _maybe_repair_syntax(
        code: str,
        *,
        mission_id: str,
        iteration: int,
        domain: str,
        node_name: str,
        role_alias: str,
    ) -> str:
        """If generated Python code fails `ast.parse`, run 1-shot syntax self-repair."""
        try:
            ast.parse(code)
            return code
        except SyntaxError as exc:
            err_detail = f"{type(exc).__name__}: {exc.msg} at line {exc.lineno}, col {exc.offset}"
            if exc.text:
                err_detail += f"\nOffending line: {exc.text.rstrip()}"
            repair_prompt = (
                "The Python script you generated has a syntax error before execution:\n"
                f"{err_detail}\n\n"
                f"Original script:\n```python\n{code[:6000]}\n```\n\n"
                "Fix the syntax/indentation error and return ONE complete, corrected, "
                "self-contained Python 3.12 script inside a single ```python ... ``` block "
                "with zero leading block indentation."
            )
            repaired_raw = await llm_client.complete(
                role_alias,
                get_system_prompt(node_name, domain),
                repair_prompt,
            )
            repaired_code = _extract_python_code(repaired_raw)
            summary = f"Pre-execution {type(exc).__name__} detected; ran 1-shot syntax self-repair."
            repo.log_iteration(
                mission_id,
                iteration,
                node_name,
                summary,
                {"syntax_error": err_detail, "repaired": bool(repaired_code.strip())},
            )
            await emit(
                mission_id,
                iteration,
                node_name,
                "self_repair",
                summary,
                {"error_type": type(exc).__name__},
            )
            return repaired_code if repaired_code.strip() else code

    async def _run_sandbox_with_self_repair(
        *,
        code: str,
        mission_id: str,
        iteration: int,
        domain: str,
        node_name: str,
        role_alias: str,
        title: str,
        params: dict[str, Any],
        seed: int,
        use_gpu: bool,
    ) -> tuple[str, dict[str, Any]]:
        """Run code in sandbox with 1-shot pre-run syntax & post-run runtime self-repair."""
        checked_code = await _maybe_repair_syntax(
            code,
            mission_id=mission_id,
            iteration=iteration,
            domain=domain,
            node_name=node_name,
            role_alias=role_alias,
        )
        result_dict = await _run_in_sandbox(
            sandbox,
            mission_id=mission_id,
            iteration=iteration,
            title=title,
            code=checked_code,
            params=params,
            seed=seed,
            use_gpu=use_gpu,
        )
        exit_code = int(result_dict.get("exit_code", 0 if result_dict.get("success") else 1))
        failed = (not bool(result_dict.get("success", False))) or exit_code != 0
        stderr = str(result_dict.get("stderr") or "")
        err_kind = _detect_repairable_runtime_error(stderr) if failed else None
        if not err_kind:
            return checked_code, result_dict

        # Persist & log initial failed attempt before 1-shot self-repair retry
        attempt1_title = f"{title} [attempt 1]"
        attempt1_params = {**params, "attempt": 1, "repairable_error": err_kind}
        result_dict["title"] = attempt1_title
        _persist_experiment(
            repo, mission_id, iteration, attempt1_title, result_dict, attempt1_params
        )
        repair_summary = (
            f"Attempt 1 ({result_dict.get('run_id', '?')}) failed with {err_kind}; "
            "triggering 1-shot self-repair retry."
        )
        repo.log_iteration(
            mission_id,
            iteration,
            node_name,
            repair_summary,
            {
                "attempt1_run_id": result_dict.get("run_id"),
                "error_type": err_kind,
                "exit_code": exit_code,
                "stderr_tail": stderr[-800:],
            },
        )
        await emit(
            mission_id,
            iteration,
            node_name,
            "self_repair",
            repair_summary,
            {"attempt1_run_id": result_dict.get("run_id"), "error_type": err_kind},
        )

        repair_prompt = (
            f"Your Python script failed in the sandbox with exit_code={exit_code} ({err_kind}).\n\n"
            f"Exact stderr traceback:\n```\n{stderr[-3000:]}\n```\n\n"
            f"Original script:\n```python\n{checked_code[:6000]}\n```\n\n"
            "Fix this exact error and return ONE complete, corrected, self-contained "
            "Python 3.12 script inside a single ```python ... ``` block with zero leading "
            "block indentation."
        )
        repaired_raw = await llm_client.complete(
            role_alias,
            get_system_prompt(node_name, domain),
            repair_prompt,
        )
        repaired_code = _extract_python_code(repaired_raw)
        if not repaired_code.strip():
            return checked_code, result_dict

        retry_params = {
            **params,
            "attempt": 2,
            "self_repaired_from": result_dict.get("run_id"),
            "repaired_error": err_kind,
        }
        retry_result = await _run_in_sandbox(
            sandbox,
            mission_id=mission_id,
            iteration=iteration,
            title=f"{title} [self-repair]",
            code=repaired_code,
            params=retry_params,
            seed=seed,
            use_gpu=use_gpu,
        )
        return repaired_code, retry_result

    # ------------------------------------------------------------------
    # Node 1: Principal Researcher
    # ------------------------------------------------------------------
    async def principal_researcher(state: ResearchState) -> dict[str, Any]:
        mission_id = state["mission_id"]
        iteration = int(state.get("iteration", 1))
        domain = state.get("domain", "ml_cs_math")
        await emit(
            mission_id,
            iteration,
            "principal_researcher",
            "node_start",
            "Formulating hypotheses and iteration plan",
        )

        repo.update_mission_status(mission_id, "running", current_iteration=iteration)

        prior_critiques = state.get("critiques") or []
        prior_failed = state.get("failed_history") or []
        prior_results = state.get("experiment_results") or []
        prior_ver = state.get("verification_results") or []

        ver_summary = [
            {"success": v.get("success"), "metrics": v.get("metrics")} for v in prior_ver[-2:]
        ]
        user_prompt = (
            f"Mission Title: {state.get('title', '')}\n"
            f"Domain: {domain}\n"
            f"Iteration: {iteration} of {state.get('max_iterations', 5)}\n"
            f"Objective:\n{state.get('objective', '')}\n\n"
            f"Previous Hypotheses: {json.dumps(state.get('hypotheses') or [])}\n"
            f"Recent Critiques: {json.dumps(prior_critiques[-5:])}\n"
            f"Failed Experiment History ({len(prior_failed)} entries): "
            f"{json.dumps(prior_failed[-3:], default=str)}\n"
            f"Previous Experiment Metrics: "
            f"{json.dumps([r.get('metrics') for r in prior_results[-3:]], default=str)}\n"
            f"Previous Verification Results: {json.dumps(ver_summary, default=str)}\n"
        )
        raw = await llm_client.complete(
            ROLE_PRINCIPAL,
            get_system_prompt("principal_researcher", domain),
            user_prompt,
        )
        parsed = _extract_json_block(raw) or {}
        hypotheses = parsed.get("hypotheses")
        if not isinstance(hypotheses, list) or not hypotheses:
            hypotheses = list(
                state.get("hypotheses") or [f"H1: Investigate {state.get('title', 'objective')}"]
            )
        hypotheses = [str(h) for h in hypotheses]

        plan = str(
            parsed.get("plan") or raw.strip() or f"Execute iteration {iteration} experiment."
        )
        cfg = dict(state.get("config") or {})
        use_gpu = bool(parsed.get("use_gpu", cfg.get("use_gpu", False)))
        use_openhands = bool(
            parsed.get("use_openhands", False) and cfg.get("allow_openhands", False)
        )

        summary = (
            f"Planned iteration {iteration} with {len(hypotheses)} hypothesis(es); gpu={use_gpu}."
        )
        repo.log_iteration(
            mission_id,
            iteration,
            "principal_researcher",
            summary,
            {"hypotheses": hypotheses, "use_gpu": use_gpu, "use_openhands": use_openhands},
        )
        await emit(mission_id, iteration, "principal_researcher", "node_end", summary)
        return {
            "hypotheses": hypotheses,
            "current_plan": plan,
            "use_gpu": use_gpu,
            "use_openhands": use_openhands,
            "needs_revision": False,
            "trace": append_trace(state, "principal_researcher", summary),
        }

    # ------------------------------------------------------------------
    # Node 2: Literature Scout
    # ------------------------------------------------------------------
    async def literature_scout(state: ResearchState) -> dict[str, Any]:
        mission_id = state["mission_id"]
        iteration = int(state.get("iteration", 1))
        await emit(
            mission_id,
            iteration,
            "literature_scout",
            "node_start",
            "Retrieving literature and failed experiment history",
        )

        hyp_preview = " ".join((state.get("hypotheses") or [])[:2])
        query = (
            f"{state.get('title', '')} {hyp_preview} {state.get('objective', '')[:200]}"
        ).strip()
        lit_items: list[dict[str, Any]] = list(state.get("literature_context") or [])

        if retriever is not None:
            try:
                retrieve_fn = retriever.retrieve
                sig = inspect.signature(retrieve_fn)
                kwargs: dict[str, Any] = {}
                if "domain" in sig.parameters:
                    kwargs["domain"] = state.get("domain")
                if inspect.iscoroutinefunction(retrieve_fn):
                    bundle = await retrieve_fn(query, **kwargs)
                else:
                    bundle = await asyncio.to_thread(retrieve_fn, query, **kwargs)
                lit_items.extend(_normalize_literature_items(bundle))
            except Exception as exc:
                logger.warning("HybridRetriever failed during literature_scout: %s", exc)

        cfg = dict(state.get("config") or {})
        if (
            connectors is not None
            and cfg.get("auto_literature_search", False)
            and getattr(settings, "allow_internet_literature", True)
        ):
            try:
                search_fn = connectors.search_all
                if inspect.iscoroutinefunction(search_fn):
                    ext_hits = await search_fn(query)
                else:
                    ext_hits = await asyncio.to_thread(search_fn, query)
                lit_items.extend(_normalize_literature_items(ext_hits))
            except Exception as exc:
                logger.warning("LiteratureConnectors.search_all failed: %s", exc)

        # Deduplicate literature items by title/id
        deduped_lit: list[dict[str, Any]] = []
        seen_keys: set[str] = set()
        for item in lit_items:
            key = str(
                item.get("id")
                or item.get("doc_id")
                or item.get("arxiv_id")
                or item.get("title")
                or json.dumps(item, sort_keys=True, default=str)
            )
            if key not in seen_keys:
                seen_keys.add(key)
                deduped_lit.append(item)

        # Surface prior failed experiments so dead ends are not repeated
        failed_rows: list[dict[str, Any]] = []
        try:
            failed_rows = repo.list_experiments(mission_id=mission_id, only_failed=True, limit=25)
        except Exception as exc:
            logger.debug("Could not query failed experiments: %s", exc)

        summary = (
            f"Retrieved {len(deduped_lit)} literature item(s) and {len(failed_rows)} failed run(s)."
        )
        repo.log_iteration(
            mission_id,
            iteration,
            "literature_scout",
            summary,
            {"literature_count": len(deduped_lit), "failed_count": len(failed_rows)},
        )
        await emit(mission_id, iteration, "literature_scout", "node_end", summary)
        return {
            "literature_context": deduped_lit[:30],
            "failed_history": failed_rows,
            "trace": append_trace(state, "literature_scout", summary),
        }

    # ------------------------------------------------------------------
    # Node 3: Math & Control Specialist
    # ------------------------------------------------------------------
    async def math_control_specialist(state: ResearchState) -> dict[str, Any]:
        mission_id = state["mission_id"]
        iteration = int(state.get("iteration", 1))
        domain = state.get("domain", "ml_cs_math")
        await emit(
            mission_id,
            iteration,
            "math_control_specialist",
            "node_start",
            "Deriving equations, stability bounds, and check targets",
        )

        lit_snippets = json.dumps((state.get("literature_context") or [])[:5], default=str)
        failed_attempts = json.dumps((state.get("failed_history") or [])[-3:], default=str)
        user_prompt = (
            f"Mission: {state.get('title', '')}\n"
            f"Domain: {domain}\n"
            f"Iteration: {iteration}\n"
            f"Hypotheses: {json.dumps(state.get('hypotheses') or [])}\n"
            f"Plan: {state.get('current_plan', '')}\n"
            f"Literature Context (snippets): {lit_snippets}\n"
            f"Prior Failed Attempts: {failed_attempts}\n"
            f"Prior Critiques: {json.dumps((state.get('critiques') or [])[-4:])}\n"
        )
        formulation = await llm_client.complete(
            ROLE_MATH,
            get_system_prompt("math_control_specialist", domain),
            user_prompt,
        )
        summary = f"Derived mathematical/control formulation ({len(formulation)} chars)."
        repo.log_iteration(
            mission_id,
            iteration,
            "math_control_specialist",
            summary,
            {"formulation_preview": formulation[:500]},
        )
        await emit(mission_id, iteration, "math_control_specialist", "node_end", summary)
        return {
            "math_formulation": formulation,
            "trace": append_trace(state, "math_control_specialist", summary),
        }

    # ------------------------------------------------------------------
    # Node 4: Human Approval Gate
    # ------------------------------------------------------------------
    async def approval_gate(state: ResearchState) -> dict[str, Any]:
        mission_id = state["mission_id"]
        iteration = int(state.get("iteration", 1))
        cfg = dict(state.get("config") or {})
        use_gpu = bool(state.get("use_gpu", False))
        use_openhands = bool(state.get("use_openhands", False))
        require_each = bool(cfg.get("require_approval_each_iter", False))
        require_gpu = bool(cfg.get("require_approval_for_gpu", True))

        await emit(
            mission_id, iteration, "approval_gate", "node_start", "Evaluating human approval policy"
        )

        needs_approval = require_each or (use_gpu and require_gpu) or use_openhands
        if not needs_approval:
            summary = "Auto-approved: standard CPU sandbox experiment."
            repo.log_iteration(mission_id, iteration, "approval_gate", summary, {"approved": True})
            await emit(mission_id, iteration, "approval_gate", "node_end", summary)
            return {
                "approved": True,
                "pending_approval": None,
                "resume_at_approval": False,
                "trace": append_trace(state, "approval_gate", summary),
            }

        # Check existing approval requests for this mission & iteration
        existing_approvals = repo.list_approvals(mission_id=mission_id)
        iter_approvals = [a for a in existing_approvals if int(a.get("iteration", -1)) == iteration]

        for req in iter_approvals:
            if req.get("decision") == "approved":
                summary = f"Approval {req['id']} granted by human reviewer."
                repo.update_mission_status(mission_id, "running", current_iteration=iteration)
                repo.log_iteration(
                    mission_id, iteration, "approval_gate", summary, {"approval_id": req["id"]}
                )
                await emit(mission_id, iteration, "approval_gate", "node_end", summary)
                return {
                    "approved": True,
                    "pending_approval": req,
                    "resume_at_approval": False,
                    "trace": append_trace(state, "approval_gate", summary),
                }
            if req.get("decision") == "rejected":
                note = req.get("reviewer_note") or "Rejected by human reviewer."
                summary = f"Approval {req['id']} rejected: {note}"
                repo.update_mission_status(mission_id, "paused", current_iteration=iteration)
                repo.log_iteration(
                    mission_id, iteration, "approval_gate", summary, {"approval_id": req["id"]}
                )
                await emit(mission_id, iteration, "approval_gate", "approval_rejected", summary)
                critiques = list(state.get("critiques") or [])
                critiques.append(f"[Human Rejection iter {iteration}] {note}")
                return {
                    "approved": False,
                    "pending_approval": req,
                    "resume_at_approval": False,
                    "critiques": critiques,
                    "trace": append_trace(state, "approval_gate", summary),
                }

        pending = next((a for a in iter_approvals if a.get("decision") == "pending"), None)
        if pending is None:
            if use_openhands:
                action_type = "openhands_repo_edit"
                description = (
                    f"Iteration {iteration}: Authorize OpenHands multi-file repository task."
                )
            elif use_gpu:
                action_type = "gpu_experiment_sweep"
                description = (
                    f"Iteration {iteration}: Authorize GPU-accelerated sandbox experiment on Thor."
                )
            else:
                action_type = "iteration_execution"
                description = (
                    f"Iteration {iteration}: Authorize experiment execution "
                    "(require_approval_each_iter=True)."
                )

            resume_state = json.loads(
                json.dumps(
                    {
                        "iteration": iteration,
                        "hypotheses": list(state.get("hypotheses") or []),
                        "current_plan": str(state.get("current_plan") or ""),
                        "literature_context": list(state.get("literature_context") or []),
                        "failed_history": list(state.get("failed_history") or []),
                        "math_formulation": str(state.get("math_formulation") or ""),
                        "critiques": list(state.get("critiques") or []),
                        "experiment_results": list(state.get("experiment_results") or []),
                        "verification_results": list(state.get("verification_results") or []),
                        "use_gpu": use_gpu,
                        "use_openhands": use_openhands,
                        "pending_approval": None,
                    },
                    default=str,
                )
            )
            pending = repo.create_approval(
                mission_id=mission_id,
                iteration=iteration,
                action_type=action_type,
                description=description,
                payload_json={
                    "iteration": iteration,
                    "use_gpu": use_gpu,
                    "use_openhands": use_openhands,
                    "plan_preview": (state.get("current_plan") or "")[:600],
                    "resume_state": resume_state,
                },
            )

        repo.update_mission_status(mission_id, "awaiting_approval", current_iteration=iteration)
        summary = f"Paused awaiting human approval ({pending['id']}: {pending['action_type']})."
        repo.log_iteration(
            mission_id, iteration, "approval_gate", summary, {"approval_id": pending["id"]}
        )
        await emit(
            mission_id,
            iteration,
            "approval_gate",
            "awaiting_approval",
            summary,
            {"approval_id": pending["id"], "action_type": pending["action_type"]},
        )
        return {
            "approved": False,
            "pending_approval": pending,
            "resume_at_approval": False,
            "trace": append_trace(state, "approval_gate", summary),
        }

    def route_after_approval(state: ResearchState) -> str:
        if state.get("approved", False):
            return "coding_experiment_agent"
        return END

    # ------------------------------------------------------------------
    # Node 5: Coding & Experiment Agent
    # ------------------------------------------------------------------
    async def coding_experiment_agent(state: ResearchState) -> dict[str, Any]:
        mission_id = state["mission_id"]
        iteration = int(state.get("iteration", 1))
        domain = state.get("domain", "ml_cs_math")
        use_gpu = bool(state.get("use_gpu", False))
        use_openhands = bool(state.get("use_openhands", False))

        await emit(
            mission_id,
            iteration,
            "coding_experiment_agent",
            "node_start",
            "Generating and executing sandbox experiment",
        )

        failed_runs = json.dumps((state.get("failed_history") or [])[-3:], default=str)
        user_prompt = (
            f"Mission: {state.get('title', '')}\n"
            f"Domain: {domain}\n"
            f"Iteration: {iteration}\n"
            f"Plan:\n{state.get('current_plan', '')}\n\n"
            f"Mathematical / Control Formulation:\n{state.get('math_formulation', '')}\n\n"
            f"Prior Critiques to Address:\n{json.dumps((state.get('critiques') or [])[-4:])}\n\n"
            f"Failed Runs to Avoid Repeating:\n{failed_runs}\n"
        )
        raw_response = await llm_client.complete(
            ROLE_CODER,
            get_system_prompt("coding_experiment_agent", domain),
            user_prompt,
        )
        code = _extract_python_code(raw_response)

        exp_title = f"Iteration {iteration}: {state.get('title', 'experiment')[:80]}"
        exp_params = {
            "domain": domain,
            "iteration": iteration,
            "use_gpu": use_gpu,
            "role": "coding_experiment_agent",
        }

        if use_openhands and openhands is not None:
            from thor_lab.sandbox.openhands_adapter import OpenHandsTask

            oh_task = OpenHandsTask(
                mission_id=mission_id,
                task_id=f"{mission_id[:8]}-oh-iter{iteration}",
                instruction=state.get("current_plan", "") or state.get("objective", ""),
            )
            oh_run = getattr(openhands, "run_task", None) or openhands.run
            if inspect.iscoroutinefunction(oh_run):
                oh_res = await oh_run(oh_task)
            else:
                oh_res = await asyncio.to_thread(oh_run, oh_task)
            result_dict = _serialize_result(oh_res)
            status_val = str(result_dict.get("status") or "").lower()
            result_dict["success"] = status_val in {"completed", "finished", "done", "ok"}
            result_dict["exit_code"] = 0 if result_dict["success"] else 1
            result_dict.setdefault("execution_mode", "openhands")
            result_dict.setdefault("run_id", oh_task.task_id)
            result_dict.setdefault("stdout", str(result_dict.get("summary") or ""))
            result_dict.setdefault("stderr", str(result_dict.get("test_output") or ""))
            result_dict.setdefault(
                "metrics", {"changed_files": len(result_dict.get("changed_files") or [])}
            )
        else:
            code, result_dict = await _run_sandbox_with_self_repair(
                code=code,
                mission_id=mission_id,
                iteration=iteration,
                domain=domain,
                node_name="coding_experiment_agent",
                role_alias=ROLE_CODER,
                title=exp_title,
                params=exp_params,
                seed=42 + iteration,
                use_gpu=use_gpu,
            )

        result_dict["title"] = exp_title
        persisted = _persist_experiment(
            repo, mission_id, iteration, exp_title, result_dict, exp_params
        )
        result_dict["db_id"] = persisted.get("id")

        exp_results = list(state.get("experiment_results") or [])
        exp_results.append(result_dict)

        failed_history = list(state.get("failed_history") or [])
        if not result_dict.get("success", False):
            failed_history.append(persisted)

        summary = (
            f"Run {result_dict.get('run_id', '?')} finished: "
            f"success={result_dict.get('success')}, exit={result_dict.get('exit_code')}, "
            f"metrics={result_dict.get('metrics')}"
        )
        repo.log_iteration(
            mission_id,
            iteration,
            "coding_experiment_agent",
            summary,
            {
                "run_id": result_dict.get("run_id"),
                "success": result_dict.get("success"),
                "metrics": result_dict.get("metrics"),
                "plot_paths": result_dict.get("plot_paths"),
            },
        )
        await emit(
            mission_id,
            iteration,
            "coding_experiment_agent",
            "node_end",
            summary,
            {"run_id": result_dict.get("run_id"), "success": result_dict.get("success")},
        )
        return {
            "experiment_code": code,
            "experiment_results": exp_results,
            "failed_history": failed_history,
            "trace": append_trace(state, "coding_experiment_agent", summary),
        }

    # ------------------------------------------------------------------
    # Node 6: Adversarial Reviewer
    # ------------------------------------------------------------------
    async def adversarial_reviewer(state: ResearchState) -> dict[str, Any]:
        mission_id = state["mission_id"]
        iteration = int(state.get("iteration", 1))
        domain = state.get("domain", "ml_cs_math")
        await emit(
            mission_id,
            iteration,
            "adversarial_reviewer",
            "node_start",
            "Attempting adversarial falsification of results",
        )

        latest_exp = (state.get("experiment_results") or [{}])[-1]
        user_prompt = (
            f"Mission: {state.get('title', '')}\n"
            f"Domain: {domain}\n"
            f"Iteration: {iteration}\n"
            f"Hypotheses: {json.dumps(state.get('hypotheses') or [])}\n"
            f"Math Formulation:\n{(state.get('math_formulation') or '')[:2000]}\n\n"
            f"Experiment Code:\n```python\n{(state.get('experiment_code') or '')[:3000]}\n```\n\n"
            f"Latest Experiment Result:\n{json.dumps(latest_exp, default=str)[:3000]}\n"
        )
        raw = await llm_client.complete(
            ROLE_REVIEWER,
            get_system_prompt("adversarial_reviewer", domain),
            user_prompt,
        )
        parsed = _extract_json_block(raw) or {}
        critical_flaws = [str(f) for f in (parsed.get("critical_flaws") or []) if f]
        minor_concerns = [str(f) for f in (parsed.get("minor_concerns") or []) if f]
        falsification_tests = [str(f) for f in (parsed.get("falsification_tests") or []) if f]

        exp_failed = not bool(latest_exp.get("success", False))
        needs_revision = (
            bool(parsed.get("needs_revision", False)) or bool(critical_flaws) or exp_failed
        )

        critiques = list(state.get("critiques") or [])
        if exp_failed:
            critiques.append(
                f"[Iter {iteration} Execution Failure] Run {latest_exp.get('run_id', '?')} failed "
                f"(exit={latest_exp.get('exit_code')}): {(latest_exp.get('stderr') or '')[-300:]}"
            )
        for flaw in critical_flaws:
            critiques.append(f"[Iter {iteration} Critical Flaw] {flaw}")
        for concern in minor_concerns:
            critiques.append(f"[Iter {iteration} Concern] {concern}")
        for test_idea in falsification_tests:
            critiques.append(f"[Iter {iteration} Falsification Target] {test_idea}")
        if (
            not critical_flaws
            and not minor_concerns
            and not exp_failed
            and raw.strip()
            and not parsed
        ):
            critiques.append(f"[Iter {iteration} Review] {raw.strip()[:500]}")

        summary = (
            f"Adversarial review complete: {len(critical_flaws)} critical flaw(s), "
            f"needs_revision={needs_revision}."
        )
        repo.log_iteration(
            mission_id,
            iteration,
            "adversarial_reviewer",
            summary,
            {
                "critical_flaws": critical_flaws,
                "needs_revision": needs_revision,
                "falsification_tests": falsification_tests,
            },
        )
        await emit(mission_id, iteration, "adversarial_reviewer", "node_end", summary)
        return {
            "critiques": critiques,
            "needs_revision": needs_revision,
            "trace": append_trace(state, "adversarial_reviewer", summary),
        }

    # ------------------------------------------------------------------
    # Node 7: Independent Verifier
    # ------------------------------------------------------------------
    async def independent_verifier(state: ResearchState) -> dict[str, Any]:
        mission_id = state["mission_id"]
        iteration = int(state.get("iteration", 1))
        domain = state.get("domain", "ml_cs_math")
        await emit(
            mission_id,
            iteration,
            "independent_verifier",
            "node_start",
            "Running independent verification script in sandbox",
        )

        latest_exp = (state.get("experiment_results") or [{}])[-1]
        exp_json = json.dumps(latest_exp, default=str)[:2500]
        crit_json = json.dumps((state.get("critiques") or [])[-6:])
        user_prompt = (
            f"Mission: {state.get('title', '')}\n"
            f"Domain: {domain}\n"
            f"Iteration: {iteration}\n"
            f"Hypotheses: {json.dumps(state.get('hypotheses') or [])}\n"
            f"Math Formulation:\n{(state.get('math_formulation') or '')[:2000]}\n\n"
            f"Experiment Result to Independently Verify:\n{exp_json}\n\n"
            f"Adversarial Critiques / Falsification Tests:\n{crit_json}\n"
        )
        raw_ver = await llm_client.complete(
            ROLE_VERIFIER,
            get_system_prompt("independent_verifier", domain),
            user_prompt,
        )
        ver_code = _extract_python_code(raw_ver)

        ver_title = f"[verification] Iteration {iteration}: {state.get('title', 'check')[:70]}"
        ver_params = {
            "domain": domain,
            "iteration": iteration,
            "role": "independent_verifier",
            "verifies_run_id": latest_exp.get("run_id"),
        }
        ver_code, ver_result = await _run_sandbox_with_self_repair(
            code=ver_code,
            mission_id=mission_id,
            iteration=iteration,
            domain=domain,
            node_name="independent_verifier",
            role_alias=ROLE_VERIFIER,
            title=ver_title,
            params=ver_params,
            seed=1000 + iteration,
            use_gpu=False,
        )
        ver_result["title"] = ver_title

        metrics = ver_result.get("metrics") or {}
        metric_verified = metrics.get("verified", True)
        verification_passed = (
            bool(ver_result.get("success", False))
            and int(ver_result.get("exit_code", 1)) == 0
            and metric_verified is not False
        )
        ver_result["verified"] = verification_passed

        persisted = _persist_experiment(
            repo, mission_id, iteration, ver_title, ver_result, ver_params
        )
        ver_result["db_id"] = persisted.get("id")

        ver_results = list(state.get("verification_results") or [])
        ver_results.append(ver_result)

        critiques = list(state.get("critiques") or [])
        if not verification_passed:
            err_tail = (ver_result.get("stderr") or ver_result.get("stdout") or "").strip()[-300:]
            critiques.append(
                f"[Iter {iteration} Verification Failed] Run {ver_result.get('run_id', '?')} "
                f"did not pass independent check: {err_tail}"
            )

        needs_revision = bool(state.get("needs_revision", False)) or (not verification_passed)

        summary = (
            f"Independent verification {ver_result.get('run_id', '?')}: "
            f"passed={verification_passed}, needs_revision={needs_revision}."
        )
        repo.log_iteration(
            mission_id,
            iteration,
            "independent_verifier",
            summary,
            {
                "run_id": ver_result.get("run_id"),
                "verification_passed": verification_passed,
                "needs_revision": needs_revision,
                "metrics": metrics,
            },
        )
        await emit(
            mission_id,
            iteration,
            "independent_verifier",
            "node_end",
            summary,
            {"verification_passed": verification_passed, "needs_revision": needs_revision},
        )
        return {
            "verification_code": ver_code,
            "verification_results": ver_results,
            "critiques": critiques,
            "needs_revision": needs_revision,
            "trace": append_trace(state, "independent_verifier", summary),
        }

    def route_after_verification(state: ResearchState) -> str:
        iteration = int(state.get("iteration", 1))
        max_iterations = int(state.get("max_iterations", 5))
        if state.get("needs_revision", False) and iteration < max_iterations:
            return "advance_iteration"
        return "research_librarian"

    async def advance_iteration(state: ResearchState) -> dict[str, Any]:
        next_iter = int(state.get("iteration", 1)) + 1
        summary = f"Advancing research loop to iteration {next_iter}."
        await emit(
            state["mission_id"], next_iter, "advance_iteration", "iteration_advance", summary
        )
        return {
            "iteration": next_iter,
            "needs_revision": False,
            "approved": False,
            "pending_approval": None,
            "resume_at_approval": False,
            "trace": append_trace(state, "advance_iteration", summary),
        }

    # ------------------------------------------------------------------
    # Node 8: Research Librarian & Epistemic Auditor
    # ------------------------------------------------------------------
    async def research_librarian(state: ResearchState) -> dict[str, Any]:
        mission_id = state["mission_id"]
        iteration = int(state.get("iteration", 1))
        domain = state.get("domain", "ml_cs_math")
        await emit(
            mission_id,
            iteration,
            "research_librarian",
            "node_start",
            "Auditing epistemic claims and rendering final report",
        )

        exp_results = list(state.get("experiment_results") or [])
        ver_results = list(state.get("verification_results") or [])
        lit_context = list(state.get("literature_context") or [])
        critiques = list(state.get("critiques") or [])

        user_prompt = (
            f"Mission: {state.get('title', '')}\n"
            f"Domain: {domain}\n"
            f"Objective: {state.get('objective', '')}\n"
            f"Hypotheses: {json.dumps(state.get('hypotheses') or [])}\n"
            f"Experiment Results: {json.dumps(exp_results, default=str)[:3500]}\n"
            f"Verification Results: {json.dumps(ver_results, default=str)[:2500]}\n"
            f"Critiques: {json.dumps(critiques[-8:])}\n"
            f"Literature References: {json.dumps(lit_context[:8], default=str)[:2000]}\n"
        )
        raw = await llm_client.complete(
            ROLE_PRINCIPAL,
            get_system_prompt("research_librarian", domain),
            user_prompt,
        )
        parsed = _extract_json_block(raw) or {}
        raw_claims = parsed.get("claims") if isinstance(parsed.get("claims"), list) else []

        claim_records: list[ClaimRecord] = []
        for item in raw_claims:
            if not isinstance(item, dict) or not item.get("statement"):
                continue
            raw_status = str(item.get("status") or EpistemicStatus.HYPOTHESIS.value).lower()
            try:
                status_enum = EpistemicStatus(raw_status)
            except ValueError:
                status_enum = EpistemicStatus.HYPOTHESIS
            provenance = item.get("provenance") or []
            if isinstance(provenance, str):
                provenance = [provenance]
            rec = ClaimRecord(
                statement=str(item["statement"]),
                status=status_enum,
                confidence=float(item.get("confidence", 0.5)),
                provenance=[str(p) for p in provenance if p],
                verified=bool(item.get("verified", False)),
                critique_notes=str(item.get("critique_notes") or ""),
            )
            claim_records.append(validate_claim_promotion(rec))

        # Synthesize deterministic fallback claims if LLM returned none
        if not claim_records:
            latest_exp = exp_results[-1] if exp_results else None
            latest_ver = ver_results[-1] if ver_results else None
            ver_ok = bool(latest_ver and latest_ver.get("verified"))
            prov: list[str] = []
            if latest_exp and latest_exp.get("run_id"):
                prov.append(str(latest_exp["run_id"]))
            if latest_ver and latest_ver.get("run_id"):
                prov.append(str(latest_ver["run_id"]))
            primary_hyp = (state.get("hypotheses") or [state.get("title", "Research objective")])[0]
            fallback_claim = ClaimRecord(
                statement=primary_hyp,
                status=(
                    EpistemicStatus.COMPUTATIONAL_RESULT
                    if ver_ok and prov
                    else EpistemicStatus.HYPOTHESIS
                ),
                confidence=0.8 if ver_ok else 0.45,
                provenance=prov,
                verified=ver_ok,
                critique_notes=""
                if ver_ok
                else "Independent verification did not confirm hypothesis.",
            )
            claim_records.append(validate_claim_promotion(fallback_claim))

        # Persist validated claims to LabRepository
        persisted_claims: list[dict[str, Any]] = []
        for rec in claim_records:
            saved = repo.record_claim(
                mission_id,
                rec.statement,
                rec.status.value,
                iteration=iteration,
                confidence=rec.confidence,
                provenance_json=rec.provenance,
                verified=rec.verified,
                critique_notes=rec.critique_notes,
            )
            persisted_claims.append(saved)

        # Combine experiment and verification runs for the full epistemic report
        all_experiments = exp_results + ver_results
        mission_meta = repo.get_mission(mission_id) or {
            "id": mission_id,
            "title": state.get("title", ""),
            "objective": state.get("objective", ""),
            "domain": domain,
            "status": "completed",
            "current_iteration": iteration,
            "max_iterations": state.get("max_iterations", 5),
        }
        mission_meta["status"] = "completed"
        mission_meta["current_iteration"] = iteration

        report_md = render_epistemic_report(
            mission=mission_meta,
            claims=claim_records,
            experiments=all_experiments,
            literature=lit_context,
            critiques=critiques,
        )

        # Save report artifact on disk
        artifact_dir = Path(settings.thor_data_dir) / "artifacts" / mission_id
        artifact_dir.mkdir(parents=True, exist_ok=True)
        report_path = artifact_dir / "report.md"
        report_path.write_text(report_md, encoding="utf-8")

        report_sha = hashlib.sha256(report_md.encode("utf-8")).hexdigest()[:16]

        # Best-effort ingestion of report notes into the local knowledge base
        if ingestion is not None:
            try:
                note_fn = getattr(ingestion, "ingest_research_note", None)
                if note_fn is not None:
                    if inspect.iscoroutinefunction(note_fn):
                        await note_fn(
                            mission_id=mission_id,
                            title=state.get("title", f"Mission {mission_id}"),
                            markdown_text=report_md,
                            domain=domain,
                        )
                    else:
                        await asyncio.to_thread(
                            note_fn,
                            mission_id=mission_id,
                            title=state.get("title", f"Mission {mission_id}"),
                            markdown_text=report_md,
                            domain=domain,
                        )
            except Exception as exc:
                logger.debug("Optional report ingestion skipped: %s", exc)

        repo.update_mission_status(
            mission_id,
            "completed",
            current_iteration=iteration,
            final_report_md=report_md,
        )

        summary = (
            f"Persisted {len(claim_records)} validated claim(s) and wrote report "
            f"(sha={report_sha}) to {report_path}."
        )
        repo.log_iteration(
            mission_id,
            iteration,
            "research_librarian",
            summary,
            {"claim_count": len(claim_records), "report_path": str(report_path)},
        )
        await emit(
            mission_id,
            iteration,
            "research_librarian",
            "mission_completed",
            summary,
            {"report_path": str(report_path), "claim_count": len(claim_records)},
        )
        return {
            "claims": [c.model_dump(mode="json") for c in claim_records],
            "final_report": report_md,
            "trace": append_trace(state, "research_librarian", summary),
        }

    # ------------------------------------------------------------------
    # Assemble LangGraph StateGraph
    # ------------------------------------------------------------------
    def route_entry(state: _GraphResearchState) -> str:
        if state.get("resume_at_approval") or (state.get("config") or {}).get(
            "_resume_at_approval"
        ):
            return "approval_gate"
        return "principal_researcher"

    graph = StateGraph(_GraphResearchState)
    graph.add_node("principal_researcher", principal_researcher)
    graph.add_node("literature_scout", literature_scout)
    graph.add_node("math_control_specialist", math_control_specialist)
    graph.add_node("approval_gate", approval_gate)
    graph.add_node("coding_experiment_agent", coding_experiment_agent)
    graph.add_node("adversarial_reviewer", adversarial_reviewer)
    graph.add_node("independent_verifier", independent_verifier)
    graph.add_node("advance_iteration", advance_iteration)
    graph.add_node("research_librarian", research_librarian)

    graph.add_conditional_edges(
        START,
        route_entry,
        {
            "principal_researcher": "principal_researcher",
            "approval_gate": "approval_gate",
        },
    )
    graph.add_edge("principal_researcher", "literature_scout")
    graph.add_edge("literature_scout", "math_control_specialist")
    graph.add_edge("math_control_specialist", "approval_gate")
    graph.add_conditional_edges(
        "approval_gate",
        route_after_approval,
        {
            "coding_experiment_agent": "coding_experiment_agent",
            END: END,
        },
    )
    graph.add_edge("coding_experiment_agent", "adversarial_reviewer")
    graph.add_edge("adversarial_reviewer", "independent_verifier")
    graph.add_conditional_edges(
        "independent_verifier",
        route_after_verification,
        {
            "advance_iteration": "advance_iteration",
            "research_librarian": "research_librarian",
        },
    )
    graph.add_edge("advance_iteration", "principal_researcher")
    graph.add_edge("research_librarian", END)

    compiled_checkpointer = (
        checkpointer if checkpointer is not None else _build_default_checkpointer(settings)
    )
    return graph.compile(checkpointer=compiled_checkpointer)
